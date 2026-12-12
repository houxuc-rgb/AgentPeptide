"""Moving random-proposal control for feedback_refinement.  THE RULES ARE FIXED HERE.

WHAT THIS ANSWERS (user decision, 2026-11-26)
---------------------------------------------
Given the same predictor feedback and the same acceptance rule, is an LLM proposal better
than a random one?  The proposer is the ONLY axis that moves.  Everything else is taken from
``FeedbackRefinement`` by inheritance rather than by copy, so the two arms cannot drift:

  * ``run()`` is NOT reimplemented.  Target selection (``choose_target``: largest threshold
    deficit, ties solubility > nonfouling > hemolysis), acceptance (``accept_candidate``:
    feasible wins outright, else the targeted property must strictly improve and no
    previously passing property may fail), the consecutive-no-progress patience (3), the
    at-most-5-evaluated-candidates cap, the trace events and the budget accounting are the
    same code objects the LLM arm runs.
  * Only ``_feedback_proposal`` is overridden.

THE PROPOSAL RULE, FIXED BEFORE THE RUN
---------------------------------------
Uniformly sample one sequence, without replacement, from the single-substitution neighbours
of the CURRENT PARENT that have not yet been evaluated in this sequence's run.  The parent
moves exactly when ``accept_candidate`` accepts, so the control walks the same distance the
LLM arm can.  Nothing about the scores, the history, the target or the rejected candidates
enters the choice: ``target``, ``history`` and ``retry_notes`` are accepted and deliberately
ignored, which is what makes this a proposer-only contrast.

If the parent has no unevaluated neighbour left, the round produces no proposal and the loop
stops; ``stop_detail = "neighbourhood_exhausted"`` records that this, and not a bad proposal,
is why.  For the 5-mers in the pilot the pool is 95 and the cap is 5 evaluated candidates, so
this cannot fire; it is a guard, not a behaviour of these runs.

TWO ASYMMETRIES TO DISCLOSE, BOTH FAVOURING THE CONTROL
-------------------------------------------------------
1. Sampling without replacement from the unevaluated pool means the control can never
   propose a revisit or a syntactically invalid edit.  The LLM arm can, and spends up to 3
   proposal attempts per round when it does.  The control therefore never wastes an attempt.
2. The control makes no LLM call at all, so it is strictly cheaper per round in tokens.  The
   matched quantity is EVALUATED CANDIDATES (predictor cost), as in EXPERIMENTS.md section
   2.2; the arms are not matched on LLM spend and cannot be.

RANDOMNESS IS EXTERNALLY INJECTED (CLAUDE.md constraint 3)
----------------------------------------------------------
One ``random.Random`` per (seed, seq_id), seeded from blake2b(f"{seed}|{seq_id}") so that a
peptide's draws do not depend on how many peptides preceded it in the invocation.  No global
random state is read or written, and no system time enters.  The derivation is recorded in
the manifest by the runner.
"""
from __future__ import annotations

import hashlib
import random

from experiments.harness.optimizers.agent import diff_edit
from experiments.feedback_refine.optimizer import FeedbackRefinement

AA = "ACDEFGHIKLMNPQRSTVWY"
RNG_DERIVATION = "blake2b(f'{seed}|{seq_id}', digest_size=8) -> int, little-endian"


def neighbours(seq: str) -> list[str]:
    """Every single substitution of ``seq``, in a fixed order (position, then residue)."""
    return [seq[:i] + a + seq[i + 1:] for i, cur in enumerate(seq) for a in AA if a != cur]


def rng_for(seed: int, seq_id: str) -> random.Random:
    digest = hashlib.blake2b(f"{seed}|{seq_id}".encode(), digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "little"))


class RandomProposalRefinement(FeedbackRefinement):
    """``FeedbackRefinement`` with the LLM proposer replaced by uniform sampling."""

    name = "random_proposal_control"

    def __init__(self, cfg, events_path=None, *, feedback_policy=None):
        # provider stays None on purpose: a stray _complete() call must raise, not silently
        # reach a model and turn this arm into a second LLM arm.
        super().__init__(cfg, None, events_path, feedback_policy=feedback_policy)
        self.exhausted = False
        self._rng = None
        self._seen = None
        self._seq_id = None

    def run(self, seq_id, start_seq, ctx):
        self._rng = rng_for(self.cfg.seed, seq_id)
        self._seen = {start_seq.strip().upper()}
        self._seq_id = seq_id
        self.exhausted = False
        self._event(event="rng", seq_id=seq_id, seed=self.cfg.seed, derivation=RNG_DERIVATION)
        return super().run(seq_id, start_seq, ctx)

    def _feedback_proposal(self, seq, scores, target, history, retry_notes, ctx):
        """Uniform draw from the parent's unevaluated single-substitution neighbours.

        ``scores``, ``target``, ``history`` and ``retry_notes`` are ignored BY DESIGN -- the
        contrast with the LLM arm is exactly that this proposer sees none of them.
        """
        pool = [n for n in neighbours(seq) if n not in self._seen]
        if not pool:
            self.exhausted = True
            return None, None, (f"neighbourhood_exhausted: all {len(neighbours(seq))} single "
                                f"substitutions of {seq} have been evaluated")
        child = self._rng.choice(pool)
        measured = diff_edit(seq, child)
        if measured["edit_class"] != "substitution":
            # unreachable by construction; a failure here means neighbours() and diff_edit()
            # disagree, which must abort rather than be retried as a "bad proposal"
            raise AssertionError(f"{seq} -> {child} is not a substitution: {measured}")
        self._seen.add(child)
        self._event(event="random_proposal", seq_id=self._seq_id, parent=seq, candidate=child,
                    pool_size=len(pool), target_ignored_by_proposer=target)
        return child, measured, None
