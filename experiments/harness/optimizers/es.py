"""ES: exhaustive single-position substitution, one round (EXPERIMENTS.md T2).

For a start sequence of length L, build every single-position substitution
(L x 19 variants), score all of them in ONE batched request through the
PredictorProxy, and keep the variant with the highest composite S.

Deterministic: no randomness, no LLM.  ``seed`` exists only because the
manifest requires one (CLAUDE.md constraint 3); it is not used.

Faithfulness to the published procedure (AUDIT.md section 6a)
-------------------------------------------------------------
The script that produced the paper's ES numbers (``nonagent_pipeline.py``)
scored the ORIGINAL sequence together with the 19*L variants and returned the
original if nothing beat it, enumerating positions left to right and amino
acids in alphabetical one-letter order with a strict ``>`` (first maximum
wins).  ``include_original=True`` (default) reproduces that.  With
``include_original=False`` the best variant is returned even if it is worse
than the start.  The experiment reports both; on the 24 matched starts they
coincide.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from .. import scoring
from ..budget import BudgetExhausted
from ..predictors import PROPERTIES
from .base import Candidate, Edit, RunContext

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"  # same order as the original script


def enumerate_substitutions(seq: str) -> List[Candidate]:
    """All L*19 single-position substitutions, position-major, alphabetical."""
    out: List[Candidate] = []
    for i, old in enumerate(seq):
        for aa in AMINO_ACIDS:
            if aa != old:
                out.append(Candidate(seq[:i] + aa + seq[i + 1:], Edit("substitution", i, old, aa)))
    return out


@dataclass
class ESResult:
    seq_id: str
    start_seq: str
    best_seq: str
    start_scores: Dict[str, float]
    best_scores: Dict[str, float]
    n_candidates: int
    best_edit: Optional[Edit]
    stop_reason: str


class ExhaustiveSubstitution:
    name = "es"

    def __init__(self, include_original: bool = True, hemolysis_scale: str = "calibrated"):
        """``hemolysis_scale``: "calibrated" (default, AUDIT.md section 9 option A) or
        "raw" (sensitivity analysis only).  The S formula is always
        ``scoring.composite_score``; only the p_hem fed into it changes."""
        if hemolysis_scale not in ("calibrated", "raw"):
            raise ValueError("hemolysis_scale must be 'calibrated' or 'raw'")
        self.include_original = include_original
        self.hemolysis_scale = hemolysis_scale

    def _score(self, p):
        if self.hemolysis_scale == "raw":
            p = dict(p)
            p["hemolysis"] = p["hemolysis_raw"]
        return scoring.score_record(p)

    def run(self, seq_id: str, start_seq: str, ctx: RunContext) -> ESResult:
        ctx.budget.start()
        tr = ctx.trace
        try:
            cands = enumerate_substitutions(start_seq)
            seqs = [start_seq] + [c.sequence for c in cands]
            pred = ctx.proxy.predict(seqs, PROPERTIES)            # one batched request
            sc = {s: self._score(pred[s.strip().upper()]) for s in seqs}
            tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=start_seq,
                     properties_evaluated=PROPERTIES, scores=sc[start_seq])

            best_seq, best_edit = start_seq, None
            best_S = sc[start_seq]["S"] if self.include_original else float("-inf")
            for step, c in enumerate(cands, 1):
                s = sc[c.sequence]
                tr.write(seq_id=seq_id, round=1, step=step, event="evaluate", parent_seq=start_seq,
                         candidate_seq=c.sequence, edit=c.edit.as_trace(),
                         properties_evaluated=PROPERTIES, scores=s)
                if s["S"] > best_S:                                # strict: first maximum wins
                    best_S, best_seq, best_edit = s["S"], c.sequence, c.edit
            if best_edit is not None:
                tr.write(seq_id=seq_id, round=1, step=len(cands), event="accept", parent_seq=start_seq,
                         candidate_seq=best_seq, edit=best_edit.as_trace(),
                         properties_evaluated=PROPERTIES, scores=sc[best_seq], accept_reason="S_best")
            tr.write(seq_id=seq_id, round=1, step=len(cands), event="stop", candidate_seq=best_seq,
                     properties_evaluated=PROPERTIES, scores=sc[best_seq],
                     stop_reason="single_round_complete")
            return ESResult(seq_id, start_seq, best_seq, sc[start_seq], sc[best_seq],
                            len(cands), best_edit, "single_round_complete")
        except BudgetExhausted:
            tr.write(seq_id=seq_id, round=0, step=0, event="stop", stop_reason="budget_exhausted")
            raise
        finally:
            ctx.budget.stop()
