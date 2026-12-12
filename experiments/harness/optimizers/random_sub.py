"""Random single-point substitution baseline (EXPERIMENTS.md T4, fixed length).

Answers [R2-是否优于随机]: the reviewer asks whether the LLM agent beats chance.
The existing anchors on the 117 initially-infeasible "looper" peptides are
ES-F 117/117, ES 105/117, agent (terra_rep1) 40/117 and a closed-form
equal-budget blind-draw expectation of 49.03.  What was missing is a baseline
that was actually RUN.  This module is it.

Two arms
--------
``feasibility`` (arm one)
    The parent never moves.  Every draw is a uniform sample, without
    replacement, from the START sequence's 1-substitution neighbourhood; the
    search returns the first feasible sequence it draws.  Fully OFFLINE: the
    recheck run already scored all 11,533 neighbours of the 117 loopers, and
    every looper has at least one feasible neighbour inside that 1-neighbourhood
    (min 2, max 96), so no new forward pass is ever needed.  Zero GPU.

``s_strict_increase`` (arm two)
    S-greedy hill climbing: a drawn candidate is accepted, and becomes the new
    parent, only when its S is strictly greater than the incumbent's.  This walks
    off the start's neighbourhood, so it needs real scoring through the
    PredictorProxy.  ``visited`` is GLOBAL across parents -- shared, not per
    parent -- or the same sequence would be drawn and charged twice.

Budget (one unit = one newly scored DISTINCT sequence)
------------------------------------------------------
``predictor_calls`` is deliberately NOT the budget unit here.  Across four
replicates of one configuration it varied by a factor of four (591 / 207 / 156 /
501): it measures cache temperature, not search effort.  A no-replacement
``visited`` set makes "distinct sequences scored" exact instead -- one draw costs
exactly one unit and a repeat draw cannot happen.  ``ctx.budget`` still does its
usual predictor accounting for the manifest; it simply does not gate the search.

Per-peptide budgets B_i come from terra_rep1 (see
``experiments/scripts/t4_random_sub.py``): the number of distinct sequences in
that peptide's ``evaluate`` events, minus one for the start sequence, which both
arms pay for outside the draw budget.

Scope
-----
Fixed length, substitutions only, position and replacement residue both uniform.
The length-matched and composition-matched controls are T7, not this module.

Randomness is injected (CLAUDE.md constraint 3): the generator is derived from
``ctx.seed`` and the ``seq_id``, so one peptide's draws do not depend on how many
peptides ran before it.  S, thresholds and feasibility come only from
``scoring`` (constraint 2); all scoring of off-table sequences goes through the
``PredictorProxy`` (constraint 1).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .. import scoring
from ..predictors import PROPERTIES, PredictorProxy
from .base import Candidate, Edit, RunContext
from .es import AMINO_ACIDS, enumerate_substitutions

ARMS = ("feasibility", "s_strict_increase")


# --------------------------------------------------------------------- table
class NeighbourTable:
    """The pre-scored 1-substitution neighbourhoods from the recheck run.

    This is not a second predictor: every row is a cached PredictorProxy output
    from ``neighbourhood_recheck_117``, which ran under the same harness config.
    S is RECOMPUTED here with ``scoring.score_record`` rather than read from the
    file's ``S`` column, so constraint 2 holds even if the file disagrees;
    ``verify_stored_S`` reports any disagreement instead of hiding it.
    """

    def __init__(self) -> None:
        self._nbrs: Dict[str, List[Candidate]] = {}
        self._scores: Dict[str, Dict[str, float]] = {}
        self._starts: Dict[str, str] = {}
        self.max_abs_S_deviation: float = 0.0
        self.n_rows: int = 0

    @classmethod
    def from_jsonl(cls, path: Path | str, expect_sha256: Optional[str] = None) -> "NeighbourTable":
        path = Path(path)
        if expect_sha256:
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            if h != expect_sha256:
                raise ValueError(
                    f"{path} sha256 {h} != expected {expect_sha256}: refusing to run on an "
                    "unidentified neighbour table")
        t = cls()
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                sid, seq = r["seq_id"], r["neighbour"]
                t._starts.setdefault(sid, r["start_seq"])
                if t._starts[sid] != r["start_seq"]:
                    raise ValueError(f"{sid}: two different start sequences in the table")
                sc = scoring.score_record(r)
                t._scores[seq] = sc
                t._nbrs.setdefault(sid, []).append(
                    Candidate(seq, Edit("substitution", int(r["position"]), r["from"], r["to"])))
                if "S" in r:
                    t.max_abs_S_deviation = max(t.max_abs_S_deviation, abs(float(r["S"]) - sc["S"]))
                t.n_rows += 1
        return t

    @property
    def seq_ids(self) -> List[str]:
        return sorted(self._nbrs)

    def start_seq(self, seq_id: str) -> str:
        return self._starts[seq_id]

    def neighbours(self, seq_id: str) -> List[Candidate]:
        return self._nbrs[seq_id]

    def n_neighbours(self, seq_id: str) -> int:
        return len(self._nbrs[seq_id])

    def lookup(self, sequence: str) -> Optional[Dict[str, float]]:
        return self._scores.get(sequence)

    def add(self, sequence: str, scores: Dict[str, float]) -> None:
        self._scores[sequence] = scores


# --------------------------------------------------------------- score source
class ScoreSource:
    """Table-first scoring with an optional PredictorProxy for off-table sequences.

    A table hit and a proxy cache hit are the same number from the same weights;
    neither is a free budget unit, because the T4 budget charges the DRAW, not
    the forward pass.  ``require_table=True`` (arm one) refuses to fall through
    to the proxy at all, which is what makes that arm provably zero-GPU.
    """

    def __init__(self, table: NeighbourTable, proxy: Optional[PredictorProxy] = None,
                 require_table: bool = False):
        self.table = table
        self.proxy = proxy
        self.require_table = require_table
        self.table_hits = 0
        self.proxy_scored = 0

    def score(self, sequence: str) -> Dict[str, float]:
        hit = self.table.lookup(sequence)
        if hit is not None:
            self.table_hits += 1
            return hit
        if self.require_table:
            raise KeyError(
                f"{sequence!r} is not in the neighbour table and require_table is set. Arm one "
                "draws only from the start's 1-neighbourhood, so this means the caller strayed.")
        if self.proxy is None:
            raise KeyError(f"{sequence!r} not in table and no proxy was given")
        pred = self.proxy.predict([sequence], PROPERTIES)[sequence.strip().upper()]
        sc = scoring.score_record(pred)
        self.table.add(sequence, sc)
        self.proxy_scored += 1
        return sc


# -------------------------------------------------------------------- result
@dataclass
class RandomSubResult:
    seq_id: str
    arm: str
    seed: int
    start_seq: str
    final_seq: str
    start_scores: Dict[str, float]
    final_scores: Dict[str, float]
    budget_allocated: int        # B_i * k, after the arm's cap
    budget_spent: int            # distinct sequences drawn and scored
    rescued: bool                # start infeasible -> final feasible
    delta_S: float
    n_accepted: int              # arm two: parent moves
    path: List[str] = field(default_factory=list)   # arm two: accepted sequences
    stop_reason: str = ""

    def row(self) -> Dict[str, object]:
        return {
            "seq_id": self.seq_id, "arm": self.arm, "seed": self.seed,
            "start_seq": self.start_seq, "final_seq": self.final_seq,
            "start_S": self.start_scores["S"], "final_S": self.final_scores["S"],
            "delta_S": self.delta_S, "rescued": self.rescued,
            "budget_allocated": self.budget_allocated, "budget_spent": self.budget_spent,
            "n_accepted": self.n_accepted, "stop_reason": self.stop_reason,
            "final_solubility": self.final_scores["solubility"],
            "final_nonfouling": self.final_scores["nonfouling"],
            "final_hemolysis": self.final_scores["hemolysis"],
            "failing": ",".join(scoring.failing_properties(
                self.final_scores["solubility"], self.final_scores["nonfouling"],
                self.final_scores["hemolysis"])),
        }


def _rng_for(seed: int, seq_id: str) -> np.random.Generator:
    """Per-peptide generator derived from the run seed, order-independent."""
    tag = int.from_bytes(hashlib.sha256(seq_id.encode()).digest()[:8], "big")
    return np.random.default_rng([int(seed), tag])


# ----------------------------------------------------------------- optimizer
class RandomSubstitution:
    """Uniform random single-point substitution, no replacement, two accept rules."""

    name = "random_sub"

    def __init__(self, arm: str, table: NeighbourTable, source: ScoreSource):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
        self.arm = arm
        self.table = table
        self.source = source

    # arm one samples the start's stored neighbourhood; arm two must enumerate,
    # because the parent moves off the table.  Same move set either way: the
    # L*19 fixed-length single substitutions of es.enumerate_substitutions.
    def _candidates(self, seq_id: str, parent: str, start_seq: str) -> List[Candidate]:
        if self.arm == "feasibility" or parent == start_seq:
            return self.table.neighbours(seq_id)
        return enumerate_substitutions(parent)

    def run(self, seq_id: str, start_seq: str, ctx: RunContext, *,
            budget_draws: int, start_scores: Dict[str, float],
            cap_to_neighbourhood: Optional[bool] = None) -> RandomSubResult:
        """One peptide, one seed.

        ``budget_draws`` is B_i * k.  Arm one caps it at n_i (drawing more than
        the whole neighbourhood is impossible without replacement); arm two has
        no hard cap, since it can keep walking.

        ``start_scores`` is supplied by the caller rather than scored here.  A
        sequence is not among its own single-substitution neighbours, so the
        start is never a row of the neighbour table, and arm one must not reach
        for the proxy to get it -- that would put a forward pass into the arm
        that is supposed to be provably offline.  The start is also NOT charged
        to the draw budget: B_i was derived net of it.
        """
        if budget_draws < 0:
            raise ValueError("budget_draws must be >= 0")
        if cap_to_neighbourhood is None:
            cap_to_neighbourhood = (self.arm == "feasibility")

        tr, rng = ctx.trace, _rng_for(ctx.seed, seq_id)
        B = min(budget_draws, self.table.n_neighbours(seq_id)) if cap_to_neighbourhood else budget_draws

        start_sc = scoring.score_record(start_scores)   # constraint 2: S recomputed, never read in
        tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=start_seq,
                 properties_evaluated=PROPERTIES, scores=start_sc)

        visited = {start_seq}
        parent, parent_sc = start_seq, start_sc
        best_S = start_sc["S"]
        spent, n_accepted, step = 0, 0, 0
        path: List[str] = []
        stop_reason = "budget_exhausted"

        while spent < B:
            pool = [c for c in self._candidates(seq_id, parent, start_seq)
                    if c.sequence not in visited]
            if not pool:
                stop_reason = "neighbourhood_exhausted"
                break
            cand = pool[int(rng.integers(len(pool)))]
            visited.add(cand.sequence)
            spent += 1                            # the budget is charged HERE, on the draw
            step += 1
            edit = cand.edit.as_trace() if cand.edit else None
            tr.write(seq_id=seq_id, round=step, step=step, event="propose", parent_seq=parent,
                     candidate_seq=cand.sequence, edit=edit)
            sc = self.source.score(cand.sequence)
            tr.write(seq_id=seq_id, round=step, step=step, event="evaluate", parent_seq=parent,
                     candidate_seq=cand.sequence, edit=edit,
                     properties_evaluated=PROPERTIES, scores=sc)

            if self.arm == "feasibility":
                ok = scoring.is_feasible(sc["solubility"], sc["nonfouling"], sc["hemolysis"])
                tr.write(seq_id=seq_id, round=step, step=step,
                         event="accept" if ok else "reject", parent_seq=parent,
                         candidate_seq=cand.sequence, edit=edit,
                         properties_evaluated=PROPERTIES, scores=sc,
                         accept_reason="feasible" if ok else "infeasible")
                if ok:                            # hit and stop
                    parent, parent_sc = cand.sequence, sc
                    n_accepted, path, stop_reason = 1, [cand.sequence], "feasible_found"
                    break
            else:
                ok = sc["S"] > best_S
                tr.write(seq_id=seq_id, round=step, step=step,
                         event="accept" if ok else "reject", parent_seq=parent,
                         candidate_seq=cand.sequence, edit=edit,
                         properties_evaluated=PROPERTIES, scores=sc,
                         accept_reason="S_strict_increase" if ok else "S_not_improved")
                if ok:
                    parent, parent_sc, best_S = cand.sequence, sc, sc["S"]
                    n_accepted += 1
                    path.append(cand.sequence)

        tr.write(seq_id=seq_id, round=step, step=step, event="stop", candidate_seq=parent,
                 properties_evaluated=PROPERTIES, scores=parent_sc, stop_reason=stop_reason)

        start_feasible = scoring.is_feasible(
            start_sc["solubility"], start_sc["nonfouling"], start_sc["hemolysis"])
        final_feasible = scoring.is_feasible(
            parent_sc["solubility"], parent_sc["nonfouling"], parent_sc["hemolysis"])
        return RandomSubResult(
            seq_id=seq_id, arm=self.arm, seed=ctx.seed, start_seq=start_seq, final_seq=parent,
            start_scores=start_sc, final_scores=parent_sc,
            budget_allocated=B, budget_spent=spent,
            rescued=(not start_feasible) and final_feasible,
            delta_S=parent_sc["S"] - start_sc["S"], n_accepted=n_accepted,
            path=path, stop_reason=stop_reason)


# ------------------------------------------------------------- closed form
def closed_form_rescue_expectation(n_i: int, n_feasible: int, budget: int) -> float:
    """P(arm one rescues) = 1 - C(n-f, B)/C(n, B): no feasible draw in B tries.

    The analytic check on the simulation.  At k=1 this sums to 49.03 over the
    117 loopers, which is the number quoted as the equal-budget blind-draw
    expectation; the simulation has to land on it within seed noise.
    """
    from math import comb
    b = min(budget, n_i)
    if b <= 0 or n_feasible <= 0:
        return 0.0
    if n_i - n_feasible < b:
        return 1.0
    return 1.0 - comb(n_i - n_feasible, b) / comb(n_i, b)
