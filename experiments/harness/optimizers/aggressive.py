"""Aggressive refinement, ported from ``refine_pipeline.py`` into the harness (AUDIT 24).

Origin
------
The manuscript's "aggressive agent" was a rule script (``benchmark_V1/second_result/refine_pipeline.py``) whose bookkeeping and
decisions were deterministic; an LLM "orchestrator" only executed the tool calls (apply the proposed edit, call the three
predictors, pass the scores back).  This module is that decision logic, UNCHANGED, with three infrastructure substitutions
required by CLAUDE.md:

  * predictions come from ``PredictorProxy`` (constraint 1), not from scores typed in by an orchestrator;
  * S, thresholds and feasibility come from ``scoring.py`` (constraint 2) instead of the script's own copies;
  * the round budget comes from the config (``max_rounds_aggressive``, default 8 = the script's MAX_ROUNDS).

Unchanged on purpose (T5 territory, do not touch here): the candidate priority lists (``_candidates_for``), ``_apply``,
``_propose`` (first untried candidate in priority order, length 3..20), ``_choose_target``'s priority
(hemolysis > solubility > non-fouling > smallest contribution), the acceptance rule (S strictly higher, or fail -> pass) and
the ``tried`` bookkeeping.  Equivalence with the original functions is tested against the original file
(``experiments/tests/test_aggressive.py``).

Known, documented differences
-----------------------------
  * Hemolysis boundary: the script used ``hem < 0.5`` (strict); ``scoring`` is inclusive (``<=``, as in the manuscript).  Only
    differs when a score equals the threshold exactly.
  * The ESM2 fallback (when every priority candidate was tried) calls ``esm2_mutate`` as the orchestrator did.

Termination modes
-----------------
  ``legacy``: only the round budget (what the script did; it never stopped on feasibility, AUDIT section 1).
  ``t13``   : the code-enforced conditions of T13 (``termination.TerminationController``, condition ``aggressive``):
              feasible_at_start / feasible / rounds_exhausted / no_progress_*.  NEW revision behaviour, to be disclosed.
Both are reported; neither changes proposal, acceptance or scoring.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import scoring
from ..budget import BudgetExhausted
from ..config import HarnessConfig, load_config
from ..predictors import PROPERTIES
from ..termination import StopDecision, TerminationController
from .base import Edit, RunContext

HYDROPHOBIC = set("AILMFWVYC")
CATIONIC = set("KRH")
MIN_LEN = 3
MAX_LEN = 20

MODES = ("legacy", "t13")


def apply_edit(seq: str, op: str, pos: int, aa: str) -> Optional[str]:
    if op == "substitute":
        if pos < 0 or pos >= len(seq):
            return None
        return seq[:pos] + aa + seq[pos + 1:]
    if op == "insert":
        if pos < 0 or pos > len(seq):
            return None
        return seq[:pos] + aa + seq[pos:]
    if op == "delete":
        if pos < 0 or pos >= len(seq):
            return None
        return seq[:pos] + seq[pos + 1:]
    return None


def candidates_for(seq: str, target: str) -> List[Tuple[str, int, str]]:
    """(op, pos, aa) in priority order for the target property (verbatim from refine_pipeline.py)."""
    out: List[Tuple[str, int, str]] = []
    if target == "hemolysis":
        for new_aa in "PGSDETN":
            for i, aa in enumerate(seq):
                if aa in HYDROPHOBIC and aa != new_aa:
                    out.append(("substitute", i, new_aa))
        for new_aa in "PGEDSN":
            for i, aa in enumerate(seq):
                if aa in CATIONIC and aa != new_aa:
                    out.append(("substitute", i, new_aa))
        for new_aa in "PG":
            for i in range(1, len(seq)):
                out.append(("insert", i, new_aa))
        for i, aa in enumerate(seq):
            if aa in HYDROPHOBIC or aa in CATIONIC:
                out.append(("delete", i, ""))
        for new_aa in "PGS":
            for i, aa in enumerate(seq):
                if aa != new_aa:
                    out.append(("substitute", i, new_aa))
    elif target == "solubility":
        for new_aa in "EDKRSNTQ":
            for i, aa in enumerate(seq):
                if aa in HYDROPHOBIC and aa != new_aa:
                    out.append(("substitute", i, new_aa))
        for new_aa in "EDK":
            out.append(("insert", 0, new_aa))
            out.append(("insert", len(seq), new_aa))
        for i, aa in enumerate(seq):
            if aa in HYDROPHOBIC:
                out.append(("delete", i, ""))
        for new_aa in "ESK":
            for i, aa in enumerate(seq):
                if aa != new_aa:
                    out.append(("substitute", i, new_aa))
    elif target == "non_fouling":
        for new_aa in "SGTNQ":
            for i, aa in enumerate(seq):
                if (aa in HYDROPHOBIC or aa in CATIONIC) and aa != new_aa:
                    out.append(("substitute", i, new_aa))
        for new_aa in "SG":
            out.append(("insert", 0, new_aa))
            out.append(("insert", len(seq), new_aa))
        for new_aa in "SGT":
            for i, aa in enumerate(seq):
                if aa != new_aa:
                    out.append(("substitute", i, new_aa))
    return out


def propose(seq: str, target: str, tried) -> Optional[Tuple[str, int, str, str]]:
    seen = set()
    for op, pos, aa in candidates_for(seq, target):
        new_seq = apply_edit(seq, op, pos, aa)
        if not new_seq or new_seq == seq:
            continue
        if not (MIN_LEN <= len(new_seq) <= MAX_LEN):
            continue
        if new_seq in tried or new_seq in seen:
            continue
        seen.add(new_seq)
        return op, pos, aa, new_seq
    return None


def choose_target(sol: float, nf: float, hem: float) -> str:
    """Priority hemolysis > solubility > non-fouling; if all pass, the smallest contribution.  Thresholds from scoring.py."""
    failing = set(scoring.failing_properties(sol, nf, hem))
    if "hemolysis" in failing:
        return "hemolysis"
    if "solubility" in failing:
        return "solubility"
    if "nonfouling" in failing:
        return "non_fouling"
    contribs = {"solubility": sol, "non_fouling": nf, "hemolysis": 1.0 - hem}
    return min(contribs, key=lambda k: contribs[k])


def accept(prev: Dict[str, float], cand: Dict[str, float]) -> Tuple[bool, str]:
    """Strictly higher S, or a fail -> pass transition (verbatim rule; feasibility from scoring.py)."""
    prev_ok = scoring.is_feasible(prev["solubility"], prev["nonfouling"], prev["hemolysis"])
    cand_ok = scoring.is_feasible(cand["solubility"], cand["nonfouling"], cand["hemolysis"])
    if cand["S"] > prev["S"]:
        return True, "S_improved"
    if not prev_ok and cand_ok:
        return True, "threshold_met"
    return False, "no_improvement"


def _edit_for_trace(old: str, new: str, op: str, pos: int, aa: str) -> Dict[str, Any]:
    if op == "substitute":
        return Edit("substitution", pos, old[pos], aa).as_trace()
    if op == "insert":
        return Edit("insertion", pos, "", aa).as_trace()
    return Edit("deletion", pos, old[pos], "").as_trace()


def _diff_edit(old: str, new: str) -> Dict[str, Any]:
    """Trace edit for an ESM2 fallback proposal (single substitution; anything else is logged as a substitution at the first diff)."""
    i = next((k for k in range(min(len(old), len(new))) if old[k] != new[k]), 0)
    return Edit("substitution", i, old[i] if i < len(old) else "", new[i] if i < len(new) else "").as_trace()


@dataclass
class AggressiveResult:
    seq_id: str
    start_seq: str
    final_seq: str
    start_scores: Dict[str, float]
    final_scores: Dict[str, float]
    rounds: int
    stop_reason: str
    n_esm2: int
    path: List[str] = field(default_factory=list)      # accepted sequences, in order, starting with the start


class AggressiveRefinement:
    name = "aggressive"

    def __init__(self, mode: str = "legacy", cfg: Optional[HarnessConfig] = None,
                 esm2: Optional[Callable[[str], str]] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.cfg = cfg or load_config()
        self.max_rounds = self.cfg.termination.max_rounds("aggressive")
        self._esm2 = esm2

    def _esm2_fn(self) -> Callable[[str], str]:
        if self._esm2 is None:
            from tools.mutation import esm2_mutate
            self._esm2 = esm2_mutate
        return self._esm2

    @staticmethod
    def _evaluate(seq: str, ctx: RunContext) -> Dict[str, float]:
        return scoring.score_record(ctx.proxy.predict([seq], PROPERTIES)[seq.strip().upper()])

    def run(self, seq_id: str, start_seq: str, ctx: RunContext) -> AggressiveResult:
        ctx.budget.start()
        tr = ctx.trace
        ctl = TerminationController(self.cfg, "aggressive") if self.mode == "t13" else None
        cur_seq = start_seq
        try:
            cur = self._evaluate(start_seq, ctx)
            orig = cur
            tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=start_seq,
                     properties_evaluated=PROPERTIES, scores=cur)
            tried = {start_seq}
            path = [start_seq]
            rounds = n_esm2 = 0
            reason = "rounds_exhausted" if self.mode == "legacy" else ""
            if ctl is not None:
                d = ctl.observe_start(start_seq, {"sol": cur["solubility"], "nf": cur["nonfouling"], "hem": cur["hemolysis"]})
                if d is not None:
                    self._stop(tr, seq_id, 0, cur_seq, cur, d.reason)
                    return AggressiveResult(seq_id, start_seq, cur_seq, orig, cur, 0, d.reason, 0, path)
            while rounds < self.max_rounds:
                target = choose_target(cur["solubility"], cur["nonfouling"], cur["hemolysis"])
                prop = propose(cur_seq, target, tried)
                used_esm2 = prop is None
                if prop is None:
                    new_seq = self._esm2_fn()(cur_seq)
                    edit = _diff_edit(cur_seq, new_seq)
                    n_esm2 += 1
                else:
                    op, pos, aa, new_seq = prop
                    edit = _edit_for_trace(cur_seq, new_seq, op, pos, aa)
                rounds += 1
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="propose", parent_seq=cur_seq,
                         candidate_seq=new_seq, edit=edit)
                sc = self._evaluate(new_seq, ctx)
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="evaluate", parent_seq=cur_seq,
                         candidate_seq=new_seq, edit=edit, properties_evaluated=PROPERTIES, scores=sc)
                ok, why = accept(cur, sc)
                tr.write(seq_id=seq_id, round=rounds, step=rounds, event="accept" if ok else "reject",
                         parent_seq=cur_seq, candidate_seq=new_seq, edit=edit, properties_evaluated=PROPERTIES,
                         scores=sc, accept_reason=why + ("|esm2" if used_esm2 else ""))
                tried.add(new_seq)
                if ok:
                    cur_seq, cur = new_seq, sc
                    path.append(cur_seq)
                if ctl is not None:
                    d = ctl.observe(new_seq, "mutate", {"sol": sc["solubility"], "nf": sc["nonfouling"], "hem": sc["hemolysis"]})
                    if d is not None:
                        self._stop(tr, seq_id, rounds, cur_seq, cur, d.reason)
                        return AggressiveResult(seq_id, start_seq, cur_seq, orig, cur, rounds, d.reason, n_esm2, path)
            if ctl is None:
                self._stop(tr, seq_id, rounds, cur_seq, cur, "rounds_exhausted")
            return AggressiveResult(seq_id, start_seq, cur_seq, orig, cur, rounds, reason or "rounds_exhausted", n_esm2, path)
        except BudgetExhausted:
            tr.write(seq_id=seq_id, round=0, step=0, event="stop", stop_reason="budget_exhausted")
            raise
        finally:
            ctx.budget.stop()

    @staticmethod
    def _stop(tr, seq_id, rounds, seq, sc, reason):
        tr.write(seq_id=seq_id, round=rounds, step=rounds, event="stop", candidate_seq=seq,
                 properties_evaluated=PROPERTIES, scores=sc, stop_reason=reason)
