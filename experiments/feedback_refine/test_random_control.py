"""Offline tests for the random-proposal control; no model, GPU or network calls.

What these pin down is the claim the arm rests on: the proposer is the ONLY thing that
differs from FeedbackRefinement, and it is a uniform draw from the unevaluated neighbourhood
of the CURRENT parent.
"""
from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace

from experiments.harness.budget import Budget
from experiments.harness.optimizers.agent import load_agent_config
from experiments.harness.optimizers.base import RunContext
from experiments.feedback_refine.optimizer import FeedbackPolicy
from experiments.feedback_refine.random_control import (AA, RandomProposalRefinement,
                                                        neighbours, rng_for)
from experiments.feedback_refine.test_feedback import FakeProxy, FakeTrace, scores


class AllScores(dict):
    """Every sequence infeasible on hemolysis, so the loop always keeps proposing."""

    def __missing__(self, key):
        return scores(.8, .8, .8)


class Feasible(dict):
    def __init__(self, winner):
        super().__init__()
        self.winner = winner

    def __missing__(self, key):
        return scores(.9, .9, .1) if key == self.winner else scores(.8, .8, .8)


class RandomControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = replace(load_agent_config("experiments/config/agent_conservative.toml"), seed=3)

    def drive(self, values, start="SSSDS", policy=None, seed=None):
        cfg = self.cfg if seed is None else replace(self.cfg, seed=seed)
        proxy = FakeProxy(values)
        trace = FakeTrace()
        ctx = RunContext(proxy=proxy, budget=Budget(), trace=trace, seed=cfg.seed)
        opt = RandomProposalRefinement(cfg, feedback_policy=policy)
        return opt.run("id", start, ctx), opt, proxy, trace

    def test_neighbourhood_is_every_single_substitution_once(self):
        nb = neighbours("SSSDS")
        self.assertEqual(len(nb), 5 * (len(AA) - 1))
        self.assertEqual(len(set(nb)), len(nb))
        self.assertNotIn("SSSDS", nb)
        for n in nb:
            self.assertEqual(sum(1 for a, b in zip("SSSDS", n) if a != b), 1)

    def test_proposals_are_unevaluated_neighbours_of_the_moving_parent(self):
        # nothing is ever feasible and nothing improves, so the patience of 3 consecutive
        # rejected candidates ends the run before the cap of 5
        result, opt, proxy, _ = self.drive(AllScores())
        self.assertEqual(result.stop_reason, "no_acceptable_progress")
        evaluated = proxy.calls
        self.assertEqual(evaluated[0], "SSSDS")
        self.assertEqual(len(set(evaluated)), len(evaluated), "a sequence was re-evaluated")
        # every candidate is distance 1 from the parent it was proposed from; with no
        # acceptance the parent never moves, so that parent is the start
        for cand in evaluated[1:]:
            self.assertEqual(sum(1 for a, b in zip("SSSDS", cand) if a != b), 1)

    def test_parent_moves_on_acceptance(self):
        # SDSDS is accepted (hemolysis improves), so later draws must neighbour IT
        values = AllScores()
        values["SDSDS"] = scores(.8, .8, .6)
        result, opt, proxy, _ = self.drive(values)
        if result.final_seq == "SDSDS":
            later = proxy.calls[proxy.calls.index("SDSDS") + 1:]
            for cand in later:
                self.assertEqual(sum(1 for a, b in zip("SDSDS", cand) if a != b), 1)
        else:  # SDSDS was never drawn in 5 tries; the premise of the test did not occur
            self.assertNotIn("SDSDS", proxy.calls)

    def test_no_provider_is_ever_consulted(self):
        _, opt, _, _ = self.drive(AllScores())
        self.assertIsNone(opt.provider)
        events = [e["event"] for e in opt._events]
        self.assertNotIn("llm_call", events)
        self.assertEqual(Counter(events)["random_proposal"], 3)  # patience, not the cap of 5

    def test_feasible_candidate_stops_the_loop(self):
        values = Feasible("ASSDS")
        result, _, _, _ = self.drive(values, policy=FeedbackPolicy(95, 3, 95), seed=11)
        self.assertEqual(result.stop_reason, "feasible")
        self.assertEqual(result.final_seq, "ASSDS")

    def test_exhausted_neighbourhood_is_reported(self):
        # one-residue sequence: 19 neighbours, none feasible, patience and cap above 19
        result, opt, proxy, _ = self.drive(AllScores(), start="S",
                                           policy=FeedbackPolicy(95, 3, 95))
        self.assertTrue(opt.exhausted)
        self.assertEqual(result.stop_reason, "proposal_attempts_exhausted")
        self.assertEqual(len(set(proxy.calls)), 1 + 19)

    def test_rng_depends_on_seed_and_seq_id_only(self):
        self.assertEqual([rng_for(0, "a").random() for _ in range(3)],
                         [rng_for(0, "a").random() for _ in range(3)])
        self.assertNotEqual(rng_for(0, "a").random(), rng_for(1, "a").random())
        self.assertNotEqual(rng_for(0, "a").random(), rng_for(0, "b").random())

    def test_same_seed_same_draws(self):
        a, _, pa, _ = self.drive(AllScores(), seed=7)
        b, _, pb, _ = self.drive(AllScores(), seed=7)
        self.assertEqual(pa.calls, pb.calls)
        c, _, pc, _ = self.drive(AllScores(), seed=8)
        self.assertNotEqual(pa.calls, pc.calls)


if __name__ == "__main__":
    unittest.main()
