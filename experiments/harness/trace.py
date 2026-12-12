"""JSONL decision trace (EXPERIMENTS.md section 3).

One line per decision point.  ``properties_evaluated`` is the core field for
T12: it records which predictors had actually been run for the candidate at
the moment of the decision.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .budget import Budget

EVENTS = ("propose", "evaluate", "accept", "reject", "stop")
EDIT_TYPES = ("substitution", "insertion", "deletion")
PROPERTIES = ("solubility", "nonfouling", "hemolysis")

REQUIRED_FIELDS = (
    "run_id", "seq_id", "round", "step", "event", "parent_seq", "candidate_seq",
    "edit", "properties_evaluated", "scores", "accept_reason", "stop_reason",
    "llm_calls_cumulative", "predictor_calls_cumulative",
)


class TraceSchemaError(ValueError):
    pass


def validate_event(rec: Dict[str, Any]) -> None:
    missing = [k for k in REQUIRED_FIELDS if k not in rec]
    if missing:
        raise TraceSchemaError(f"missing fields: {missing}")
    if rec["event"] not in EVENTS:
        raise TraceSchemaError(f"bad event: {rec['event']!r}")
    edit = rec["edit"]
    if edit is not None:
        if edit.get("type") not in EDIT_TYPES:
            raise TraceSchemaError(f"bad edit type: {edit.get('type')!r}")
        for k in ("position", "from", "to"):
            if k not in edit:
                raise TraceSchemaError(f"edit missing {k!r}")
    props = rec["properties_evaluated"]
    if not isinstance(props, list) or any(p not in PROPERTIES for p in props):
        raise TraceSchemaError(f"bad properties_evaluated: {props!r}")
    if rec["scores"] is not None:
        for k, v in rec["scores"].items():
            if k not in PROPERTIES and k != "S":
                raise TraceSchemaError(f"unknown score key {k!r}")
            if not isinstance(v, (int, float)):
                raise TraceSchemaError(f"score {k!r} is not numeric")
    for k in ("round", "step", "llm_calls_cumulative", "predictor_calls_cumulative"):
        if not isinstance(rec[k], int):
            raise TraceSchemaError(f"{k} must be int")


class TraceWriter:
    """Append-only JSONL writer; cumulative counters come from the Budget."""

    def __init__(self, path: Path | str, run_id: str, budget: Budget):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.budget = budget
        self._fh = open(self.path, "a", encoding="utf-8")

    def write(
        self,
        *,
        seq_id: str,
        round: int,
        step: int,
        event: str,
        parent_seq: Optional[str] = None,
        candidate_seq: Optional[str] = None,
        edit: Optional[Dict[str, Any]] = None,
        properties_evaluated: Iterable[str] = (),
        scores: Optional[Dict[str, float]] = None,
        accept_reason: Optional[str] = None,
        stop_reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec = {
            "run_id": self.run_id, "seq_id": seq_id, "round": int(round), "step": int(step),
            "event": event, "parent_seq": parent_seq, "candidate_seq": candidate_seq,
            "edit": edit, "properties_evaluated": list(properties_evaluated),
            "scores": scores, "accept_reason": accept_reason, "stop_reason": stop_reason,
            "llm_calls_cumulative": self.budget.llm_calls,
            "predictor_calls_cumulative": self.budget.predictor_calls,
        }
        validate_event(rec)
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()
        return rec

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_trace(path: Path | str) -> List[Dict[str, Any]]:
    """Parse and validate a trace file; raises ``TraceSchemaError`` on a bad line."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise TraceSchemaError(f"line {i}: invalid JSON ({e})") from e
            try:
                validate_event(rec)
            except TraceSchemaError as e:
                raise TraceSchemaError(f"line {i}: {e}") from e
            out.append(rec)
    return out
