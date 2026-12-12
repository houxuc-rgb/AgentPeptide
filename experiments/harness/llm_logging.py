"""Transparent usage logging around the OpenAI client used by ``server.py`` CLI mode.

Nothing here changes what is sent to, or returned from, the model: the wrapper
forwards ``**kwargs`` untouched (except an optional ``seed``, see below) and
returns the response object as is.  It only records.

One JSONL line per LLM call (``kind == "llm_call"``) and one per peptide
(``kind == "peptide_summary"``), written to ``<run_dir>/llm_usage.jsonl``.
The manifest (``manifest.json``) is written by ``finish()``.

Configuration comes from the environment so that the interactive CLI does not
need new arguments:

    AGENTP_RUN_DIR          output directory (enables logging when set)
    AGENTP_PEPTIDE_ID       id of the peptide being refined (default: the sequence)
    AGENTP_SEED             int; forwarded to the API as ``seed`` (best-effort
                            determinism) and recorded in the manifest
    AGENTP_LLM_TEMPERATURE  recorded in the manifest; the value actually sent is
                            set at the call sites in server.py (see TEMPERATURE)
    AGENTP_CONDITION        free text label, e.g. "conservative" / "aggressive"

Predictor accounting.  The HEAD controller calls the property models directly
(no PredictorProxy, no cache), so every request is a real forward pass.  We
count ``n_sequences`` per tool call, i.e. one predictor call = one sequence
through one property model, the same unit as ``budget.py``.  ``cache_hits`` is
therefore always 0 here.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .budget import Budget
from .manifest import write_manifest

# Main agent loop and llm_mutate_sequence share this value.
# 1.0, sent explicitly (decision: user, 2026-11-25).  The controller is gpt-6-luna, which
# accepts ONLY 1 -- 0.3 and 0.0 both return HTTP 400 "Only the default (1) value is supported"
# (verified against the live API 2026-11-25).  Sending 1.0 rather than omitting the parameter
# is what lets the manifest state the number that was in the request instead of a provider
# default documented nowhere in the run.
TEMPERATURE = 1.0
TEMPERATURE_RATIONALE = (
    "1.0, sent explicitly: gpt-6-luna rejects every other value (0.3 and 0.0 -> HTTP 400, "
    "'Only the default (1) value is supported', verified 2026-11-25), so temperature is not an "
    "available experimental control with this controller. DISCLOSE: the archived pilot ran at "
    "0.3 (AUDIT 14/32.5) and this model cannot be set to 0.3, so replicate variance here is "
    "strictly higher than in those runs -- a property of the model, not a tuning decision. "
    "NOTE: at 7e11084 the main loop sent no temperature at all (API default)."
)

PREDICT_TOOLS = ("predict_hemolysis", "predict_solubility", "predict_non_fouling")

# A model id is "pinned" only if it names an immutable dated snapshot (gpt-5.2-2025-12-11).
# Derived, not configured: a hard-coded flag here would go stale the moment the controller
# changes, and the whole point of the field is that no table may imply a pin that does not exist.
# The gpt-5.6/6/6.1/6.2 codename family has no dated ids at all (checked 2026-11-25).
_DATED_MODEL_ID = re.compile(r"-20\d{2}-\d{2}-\d{2}$")


def model_id_pinned(model_id: Optional[str]) -> bool:
    return bool(_DATED_MODEL_ID.search(model_id or ""))


def _usage_fields(resp: Any) -> Dict[str, int]:
    u = getattr(resp, "usage", None)
    if u is None:
        return {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "usage_missing": True}
    details = getattr(u, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) if details is not None else 0
    return {
        "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
        "cached_tokens": int(cached or 0),
        "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0),
    }


class UsageLogger:
    def __init__(self, run_dir: Path | str, *, model: str, condition: str = "",
                 seed: Optional[int] = None, temperature: float = TEMPERATURE,
                 config: Optional[Dict[str, Any]] = None, repo: str = ".",
                 clock: Callable[[], float] = time.monotonic):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "llm_usage.jsonl"
        self.model, self.condition, self.seed = model, condition, seed
        self.temperature = temperature
        self.config = dict(config or {})
        self.repo = repo
        self._clock = clock
        self.budget = Budget()
        self.peptide_id: Optional[str] = None
        self.start_seq: Optional[str] = None
        self.round = 0
        self._peptide_t0: Optional[float] = None
        self._calls: List[Dict[str, Any]] = []
        self._served: set = set()          # every model id the provider reported as serving a call
        self._pred_by_tool: Dict[str, int] = {}
        self._pred_tool_calls = 0
        self._peptides: List[Dict[str, Any]] = []
        # harness config (scale, thresholds, termination params) recorded in every manifest
        self.harness: Dict[str, Any] = {}

    # -- construction from env ----------------------------------------------
    @classmethod
    def from_env(cls, model: str) -> Optional["UsageLogger"]:
        run_dir = os.environ.get("AGENTP_RUN_DIR")
        if not run_dir:
            return None
        seed = os.environ.get("AGENTP_SEED")
        return cls(
            run_dir, model=model, condition=os.environ.get("AGENTP_CONDITION", ""),
            seed=int(seed) if seed not in (None, "") else None,
            temperature=float(os.environ.get("AGENTP_LLM_TEMPERATURE", TEMPERATURE)),
            repo=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        )

    # -- io ------------------------------------------------------------------
    def _emit(self, rec: Dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    # -- peptide lifecycle ---------------------------------------------------
    def begin_peptide(self, start_seq: str, peptide_id: Optional[str] = None) -> None:
        self.start_seq = start_seq
        self.peptide_id = peptide_id or os.environ.get("AGENTP_PEPTIDE_ID") or start_seq
        self.round = 0
        self._calls, self._pred_by_tool, self._pred_tool_calls = [], {}, 0
        self._pred_start = self.budget.predictor_calls
        self._peptide_t0 = self._clock()
        self.budget.start()

    def set_round(self, n: int) -> None:
        self.round = n

    def end_peptide(self, stop_reason: str = "", extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if self.peptide_id is None:
            return None
        wall = self._clock() - (self._peptide_t0 or self._clock())
        self.budget.stop()
        c = self._calls
        rec = {
            "kind": "peptide_summary", "peptide_id": self.peptide_id, "start_seq": self.start_seq,
            "condition": self.condition, "model": self.model, "temperature": self.temperature,
            "seed": self.seed, "stop_reason": stop_reason,
            "llm_calls": len(c),
            "llm_calls_agent_loop": sum(x["call_site"] == "agent_loop" for x in c),
            "llm_calls_llm_mutate": sum(x["call_site"] == "llm_mutate" for x in c),
            "prompt_tokens": sum(x["prompt_tokens"] for x in c),
            "cached_tokens": sum(x["cached_tokens"] for x in c),
            "completion_tokens": sum(x["completion_tokens"] for x in c),
            "llm_latency_s": round(sum(x["latency_s"] for x in c), 4),
            "predictor_calls": self.budget.predictor_calls - self._pred_start,
            "predictor_tool_calls": self._pred_tool_calls,
            "predictor_calls_by_tool": dict(self._pred_by_tool),
            "rounds": self.round,
            "wall_clock_s": round(wall, 4),
            **(extra or {}),
        }
        self._emit(rec)
        self._peptides.append(rec)
        self.peptide_id = None
        return rec

    # -- LLM wrapper ---------------------------------------------------------
    def create(self, client: Any, call_site: str, **kwargs: Any) -> Any:
        """Drop-in for ``client.chat.completions.create(**kwargs)``."""
        if self.seed is not None and "seed" not in kwargs:
            kwargs["seed"] = self.seed
        t0 = self._clock()
        try:
            resp = client.chat.completions.create(**kwargs)
        except Exception as e:
            self._emit({"kind": "llm_error", "peptide_id": self.peptide_id, "round": self.round,
                        "call_site": call_site, "error": repr(e),
                        "latency_s": round(self._clock() - t0, 4)})
            raise
        dt = self._clock() - t0
        u = _usage_fields(resp)
        # What the provider says SERVED the request.  An alias can be re-pointed at new weights,
        # so the requested id alone does not identify what ran; this is the only authority on it.
        # Collected per call and reduced in finish(): a run that drifted mid-flight must show
        # both ids, not the last one.
        served = getattr(resp, "model", None)
        if served:
            self._served.add(str(served))
        rec = {
            "kind": "llm_call", "peptide_id": self.peptide_id, "round": self.round,
            "call_site": call_site, "model": kwargs.get("model"),
            "model_served": served,
            "temperature": kwargs.get("temperature"), "seed": kwargs.get("seed"),
            "latency_s": round(dt, 4),
            "predictor_calls_cumulative": self.budget.predictor_calls,
            **u,
        }
        self._calls.append(rec)
        self.budget.record_llm(u["prompt_tokens"], u["completion_tokens"], u["cached_tokens"])
        self._emit(rec)
        return resp

    # -- predictor counting --------------------------------------------------
    def wrap_tool(self, name: str, fn: Callable[[dict], Any],
                  count_sequences: Callable[[Any], int]) -> Callable[[dict], Any]:
        """Wrap a predictor tool in tool_dispatch; counts sequences, then calls fn unchanged."""
        def wrapped(args: dict) -> Any:
            try:
                n = int(count_sequences(args["sequences"]))
            except Exception:
                n = 1  # unparsable input -> tool returns an error; count the attempt as 1
            self.budget.charge_predictor(n)
            self._pred_by_tool[name] = self._pred_by_tool.get(name, 0) + n
            self._pred_tool_calls += 1
            return fn(args)
        return wrapped

    # -- manifest ------------------------------------------------------------
    def finish(self, exp_id: str) -> Path:
        if self.seed is None:
            raise ValueError("AGENTP_SEED is required (constraint 3: no implicit randomness)")
        # Parity with the agent.py manifest (all five identity/determinism fields on both paths):
        # resolved id, pinned, temperature_sent, temperature_effective, seed_forwarded_to_api.
        # `temperature_sent` is False only when nothing was sent; it is NOT about whether the
        # provider honoured the value -- an unhonoured value is a 400, not a silent substitution.
        # `model_id_pinned` is False for the whole gpt-5.6/6/6.1/6.2 codename family: no dated
        # snapshot id exists for it (model list + 404 on gpt-6-luna-2026-09-14, checked 2026-11-25),
        # so the id can be re-pointed at new weights and `controller_llm_served` is the record.
        cfg = {"model": self.model, "temperature": self.temperature,
               "temperature_rationale": TEMPERATURE_RATIONALE,
               "temperature_sent": self.temperature is not None,
               "temperature_effective": (self.temperature if self.temperature is not None
                                         else "provider default (none sent)"),
               "model_id_pinned": model_id_pinned(self.model),
               "seed_forwarded_to_api": self.seed, "condition": self.condition,
               "controller_commit": "7e11084", **self.harness, **self.config}
        n = len(self._peptides)
        return write_manifest(
            self.run_dir, exp_id=exp_id, config=cfg,
            seed=self.seed,
            budget=self.budget,
            model_versions={"controller_llm": self.model,
                            # None when no call was made (e.g. feasible_at_start): absent evidence,
                            # recorded as absent rather than defaulted to the requested id.
                            "controller_llm_served": ",".join(sorted(self._served)) or None,
                            **getattr(self, "predictor_versions", {})},
            repo=self.repo,
            extra={"n_peptides": n, "per_peptide_wall_clock_s": [p["wall_clock_s"] for p in self._peptides],
                   "temperature": self.temperature, "temperature_rationale": TEMPERATURE_RATIONALE,
                   "predictor_accounting": "per-sequence per-property forwards; no cache (cache_hits=0)",
                   "hemolysis_scale": self.harness.get("hemolysis_scale"),
                   "stop_reasons": {r: sum(p["stop_reason"] == r for p in self._peptides)
                                    for r in sorted({p["stop_reason"] for p in self._peptides})},
                   "mutation_rounds_per_peptide": [p.get("mutation_rounds") for p in self._peptides]},
        )
