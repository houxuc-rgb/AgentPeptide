"""Optimizer abstraction: propose / accept / stop (EXPERIMENTS.md section 1).

Randomness comes only from ``RunContext.rng`` which is seeded from the explicit
``seed`` (CLAUDE.md constraint 3).  All predictions go through
``RunContext.proxy`` (constraint 1) and all scores through ``scoring`` (2).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import scoring
from ..budget import Budget, BudgetExhausted
from ..predictors import PROPERTIES, PredictorProxy
from ..trace import TraceWriter


@dataclass
class Edit:
    type: str          # substitution | insertion | deletion
    position: int
    from_: str
    to: str

    def as_trace(self) -> Dict[str, Any]:
        return {"type": self.type, "position": self.position, "from": self.from_, "to": self.to}


@dataclass
class Candidate:
    sequence: str
    edit: Optional[Edit] = None


@dataclass
class RunContext:
    proxy: PredictorProxy
    budget: Budget
    trace: TraceWriter
    seed: int
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        if self.seed is None or isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an explicit int")
        self.rng = np.random.default_rng(self.seed)


@dataclass
class State:
    seq_id: str
    start_seq: str
    best_seq: str
    best_scores: Dict[str, float]
    round: int = 0
    step: int = 0
    history: List[Tuple[str, Dict[str, float]]] = field(default_factory=list)


class Optimizer(ABC):
    name = "base"

    @abstractmethod
    def propose(self, state: State, ctx: RunContext) -> List[Candidate]:
        """Candidates for this round.  Empty list means nothing left to try."""

    @abstractmethod
    def accept(self, state: State, cand: Candidate, scores: Dict[str, float]) -> Tuple[bool, str]:
        """(accepted?, accept_reason) for one evaluated candidate."""

    @abstractmethod
    def stop(self, state: State, ctx: RunContext) -> Optional[str]:
        """A stop_reason string to terminate, or None to continue."""

    # ------------------------------------------------------------------ driver
    def _evaluate(self, seq: str, ctx: RunContext) -> Dict[str, float]:
        pred = ctx.proxy.predict([seq], PROPERTIES)[seq.strip().upper()]
        return scoring.score_record(pred)

    def run(self, seq_id: str, start_seq: str, ctx: RunContext) -> State:
        """Generic loop.  Subclasses that need a different control flow may override."""
        ctx.budget.start()
        tr = ctx.trace
        state: Optional[State] = None
        try:
            s0 = self._evaluate(start_seq, ctx)
            state = State(seq_id, start_seq, start_seq, s0)
            tr.write(seq_id=seq_id, round=0, step=0, event="evaluate", candidate_seq=start_seq,
                     properties_evaluated=PROPERTIES, scores=s0)
            while True:
                reason = self.stop(state, ctx)
                if reason:
                    tr.write(seq_id=seq_id, round=state.round, step=state.step, event="stop",
                             candidate_seq=state.best_seq, properties_evaluated=PROPERTIES,
                             scores=state.best_scores, stop_reason=reason)
                    break
                state.round += 1
                cands = self.propose(state, ctx)
                if not cands:
                    tr.write(seq_id=seq_id, round=state.round, step=state.step, event="stop",
                             candidate_seq=state.best_seq, properties_evaluated=PROPERTIES,
                             scores=state.best_scores, stop_reason="no_candidates")
                    break
                for cand in cands:
                    state.step += 1
                    edit = cand.edit.as_trace() if cand.edit else None
                    tr.write(seq_id=seq_id, round=state.round, step=state.step, event="propose",
                             parent_seq=state.best_seq, candidate_seq=cand.sequence, edit=edit)
                    sc = self._evaluate(cand.sequence, ctx)
                    tr.write(seq_id=seq_id, round=state.round, step=state.step, event="evaluate",
                             parent_seq=state.best_seq, candidate_seq=cand.sequence, edit=edit,
                             properties_evaluated=PROPERTIES, scores=sc)
                    ok, why = self.accept(state, cand, sc)
                    tr.write(seq_id=seq_id, round=state.round, step=state.step,
                             event="accept" if ok else "reject",
                             parent_seq=state.best_seq, candidate_seq=cand.sequence, edit=edit,
                             properties_evaluated=PROPERTIES, scores=sc, accept_reason=why)
                    state.history.append((cand.sequence, sc))
                    if ok:
                        state.best_seq, state.best_scores = cand.sequence, sc
            return state
        except BudgetExhausted:
            if state is None:  # the start sequence itself could not be scored
                tr.write(seq_id=seq_id, round=0, step=0, event="stop", stop_reason="budget_exhausted")
                raise
            # Budget ran out mid-search: end gracefully with the best-so-far.
            tr.write(seq_id=seq_id, round=state.round, step=state.step, event="stop",
                     candidate_seq=state.best_seq, properties_evaluated=PROPERTIES,
                     scores=state.best_scores, stop_reason="budget_exhausted")
            return state
        finally:
            ctx.budget.stop()
