"""Code-enforced termination of the refinement loop (T13).

Until T13 the loop's only code-level exits were API error, a text-only reply and
``max_agent_turns`` (AUDIT.md sections 10.5, 14).  Termination lived only in the prompt.
This module decides WHEN to stop.  It does not touch acceptance, edit proposal or scoring
(that is T5); S, thresholds and feasibility come from ``scoring.py``, parameters from
``experiments/config/harness.toml``.

Stop reasons (distinct values, written to the trace and to the manifest):

    feasible_at_start     start sequence already passes all three; no LLM call is made
    feasible              an evaluated candidate passes all three; no further LLM call
    rounds_exhausted      the configured number of mutation rounds has been evaluated
    no_progress_cycle     a proposal re-visited an already-evaluated sequence   (NEW behaviour)
    no_progress_plateau   N consecutive evaluated candidates without a strictly better best S (NEW)

``agent_stop`` (model answered with text), ``max_turns`` (50-turn backstop) and ``api_error``
are the pre-existing exits, reported with their own values by ``server.py``.

Precedence when several conditions hold at the same observation:
feasible > rounds_exhausted > no_progress_cycle > no_progress_plateau.

Definitions
-----------
* round: one completed evaluation (all three properties predicted for one sequence) whose
  proposal came from a mutation tool.  Generation proposals are evaluated, count for
  feasibility / best S / cycle / plateau, but do not consume the mutation-round budget.
* scores are taken from the predictor tool OUTPUTS (ground truth), not from the numbers the
  controller LLM copies into ``evaluate_results``.
* hemolysis is on the configured scale (``scoring.HEMOLYSIS_SCALE``).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from . import scoring
from .config import HarnessConfig, load_config

FEASIBLE_AT_START = "feasible_at_start"
FEASIBLE = "feasible"
ROUNDS_EXHAUSTED = "rounds_exhausted"
NO_PROGRESS_CYCLE = "no_progress_cycle"
NO_PROGRESS_PLATEAU = "no_progress_plateau"
CODE_STOP_REASONS = (FEASIBLE_AT_START, FEASIBLE, ROUNDS_EXHAUSTED, NO_PROGRESS_CYCLE, NO_PROGRESS_PLATEAU)

MUTATE_TOOLS = ("llm_mutate_sequence", "esm2_mutate_sequence")
GENERATE_TOOLS = ("generate_soluble_peptide", "generate_non_fouling_peptide", "generate_non_hemolytic_peptide")
PROP_KEY = {"predict_solubility": "sol", "predict_non_fouling": "nf", "predict_hemolysis": "hem"}


@dataclass
class StopDecision:
    reason: str
    detail: Dict[str, Any]


@dataclass
class TerminationController:
    cfg: HarnessConfig
    condition: str = "conservative"
    visited: Set[str] = field(default_factory=set)
    best_S: Optional[float] = None
    best_seq: Optional[str] = None
    mutate_rounds: int = 0
    revisits: int = 0
    plateau: int = 0
    n_candidates: int = 0

    def __post_init__(self):
        self.max_rounds = self.cfg.termination.max_rounds(self.condition)

    @staticmethod
    def _feasible(sc: Dict[str, float]) -> bool:
        return scoring.is_feasible(sc["sol"], sc["nf"], sc["hem"])

    def observe_start(self, seq: str, sc: Dict[str, float]) -> Optional[StopDecision]:
        S = scoring.composite_score(sc["sol"], sc["nf"], sc["hem"])
        self.visited.add(seq)
        self.best_S, self.best_seq = S, seq
        if self._feasible(sc):
            return StopDecision(FEASIBLE_AT_START, {"sequence": seq, "S": S})
        return None

    def observe(self, seq: str, kind: str, sc: Dict[str, float]) -> Optional[StopDecision]:
        """kind: 'mutate' | 'generate' | 'other'.  Call once per completed 3-property evaluation."""
        S = scoring.composite_score(sc["sol"], sc["nf"], sc["hem"])
        self.n_candidates += 1
        t = self.cfg.termination
        revisit = seq in self.visited
        self.visited.add(seq)
        if kind == "mutate":
            self.mutate_rounds += 1
        if revisit:
            self.revisits += 1
        if self.best_S is None or S > self.best_S:
            self.best_S, self.best_seq, self.plateau = S, seq, 0
        else:
            self.plateau += 1
        detail = {"sequence": seq, "kind": kind, "S": S, "best_S": self.best_S, "best_seq": self.best_seq,
                  "mutate_rounds": self.mutate_rounds, "revisits": self.revisits, "plateau": self.plateau}
        if self._feasible(sc):
            return StopDecision(FEASIBLE, detail)
        if self.mutate_rounds >= self.max_rounds:
            return StopDecision(ROUNDS_EXHAUSTED, {**detail, "max_rounds": self.max_rounds})
        if self.revisits >= t.revisit_limit:
            return StopDecision(NO_PROGRESS_CYCLE, {**detail, "revisit_limit": t.revisit_limit})
        if self.plateau >= t.no_progress_patience:
            return StopDecision(NO_PROGRESS_PLATEAU, {**detail, "patience": t.no_progress_patience})
        return None


def _parse_json(s: Any):
    if isinstance(s, (list, dict)):
        return s
    try:
        return json.loads(s)
    except Exception:
        return None


class LoopMonitor:
    """Observes tool calls of one refinement, assembles complete evaluations, asks the controller.

    ``on_tool(name, args, output)`` is called AFTER a tool ran (output already on the configured
    scale).  It returns a StopDecision once a code-enforced condition holds, else None.
    Malformed / unparseable tool output is ignored (the loop then simply never triggers).
    """

    def __init__(self, controller: TerminationController, trace_path: Optional[Path | str] = None,
                 peptide_id: Optional[str] = None):
        self.ctl = controller
        self.peptide_id = peptide_id
        self.trace_path = Path(trace_path) if trace_path else None
        self.pending_kind: Optional[str] = None
        self.partial: Dict[str, Dict[str, float]] = {}
        self.decision: Optional[StopDecision] = None

    def _emit(self, rec: Dict[str, Any]) -> None:
        if self.trace_path is None:
            return
        rec = {"peptide_id": self.peptide_id, **rec}
        with self.trace_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def start(self, seq: str, scores: Dict[str, float]) -> Optional[StopDecision]:
        d = self.ctl.observe_start(seq, scores)
        S = scoring.composite_score(scores["sol"], scores["nf"], scores["hem"])
        self._emit({"event": "start_eval", "sequence": seq, "scores": scores, "S": S,
                    "feasible": scoring.is_feasible(scores["sol"], scores["nf"], scores["hem"]),
                    "hemolysis_scale": scoring.HEMOLYSIS_SCALE})
        if d:
            self._finish(d)
        return d

    def _finish(self, d: StopDecision) -> None:
        self.decision = d
        self._emit({"event": "stop", "stop_reason": d.reason, **d.detail})

    def on_tool(self, name: str, args: Dict[str, Any], output: Any) -> Optional[StopDecision]:
        if self.decision is not None:
            return self.decision
        if name in MUTATE_TOOLS:
            self.pending_kind = "mutate"
            self._emit({"event": "proposal", "kind": "mutate", "tool": name, "input": args,
                        "output": str(output)[:300]})
            return None
        if name in GENERATE_TOOLS:
            self.pending_kind = "generate"
            self._emit({"event": "proposal", "kind": "generate", "tool": name, "input": args,
                        "output": str(output)[:300]})
            return None
        if name not in PROP_KEY:
            return None
        rows = _parse_json(output)
        if not isinstance(rows, list):
            return None
        for r in rows:
            if not isinstance(r, dict) or "sequence" not in r or "p_positive" not in r:
                continue
            seq = re.sub(r"\s+", "", str(r["sequence"]))
            self.partial.setdefault(seq, {})[PROP_KEY[name]] = float(r["p_positive"])
        for seq in list(self.partial):
            sc = self.partial[seq]
            if len(sc) < 3:
                continue
            del self.partial[seq]
            kind, self.pending_kind = self.pending_kind, None
            if kind is None and seq in self.ctl.visited:
                # plain re-prediction of a known sequence (e.g. the model re-checks the start
                # in Phase 0): not a proposal, neither a round nor a revisit.
                self._emit({"event": "reeval_ignored", "sequence": seq, "scores": dict(sc)})
                continue
            S = scoring.composite_score(sc["sol"], sc["nf"], sc["hem"])
            d = self.ctl.observe(seq, kind or "other", dict(sc))
            self._emit({"event": "candidate", "kind": kind or "other", "sequence": seq, "scores": dict(sc),
                        "S": S, "feasible": scoring.is_feasible(sc["sol"], sc["nf"], sc["hem"]),
                        "best_S": self.ctl.best_S, "mutate_rounds": self.ctl.mutate_rounds,
                        "revisits": self.ctl.revisits, "plateau": self.ctl.plateau})
            if d:
                self._finish(d)
                return d
        return None


def new_monitor(cfg: Optional[HarnessConfig] = None, condition: str = "conservative",
                trace_path: Optional[Path | str] = None, peptide_id: Optional[str] = None) -> LoopMonitor:
    cfg = cfg or load_config()
    return LoopMonitor(TerminationController(cfg, condition), trace_path, peptide_id)
