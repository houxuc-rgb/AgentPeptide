"""Offline behavioural tests; no model, GPU or network calls."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from experiments.harness.budget import Budget
from experiments.harness.optimizers.agent import LLMResponse, load_agent_config
from experiments.harness.optimizers.base import RunContext
from experiments.feedback_refine.optimizer import FeedbackPolicy, FeedbackRefinement, accept_candidate, choose_target


def scores(sol, nf, hem):
    return {"solubility": sol, "nonfouling": nf, "hemolysis": hem}


class FakeProxy:
    def __init__(self, values):
        self.values = values
        self.calls = []
        self.model_versions = {"fake": "test"}

    def predict(self, sequences, properties):
        self.calls.extend(sequences)
        return {s: self.values[s] for s in sequences}

    def close(self):
        pass


class FakeProvider:
    def __init__(self, replacements):
        self.replacements = iter(replacements)
        self.prompts = []

    def complete(self, messages, *, model, temperature, max_tokens, seed, tools):
        self.prompts.append(messages[0]["content"])
        aa = next(self.replacements)
        data = {"operation": "substitute", "position": 0, "amino_acid": aa}
        return LLMResponse(text=json.dumps(data), model_served=model, prompt_tokens=2,
                           completion_tokens=1, cached_tokens=0)

    def close(self):
        pass


class FakeTrace:
    def __init__(self):
        self.rows = []

    def write(self, **row):
        self.rows.append(row)


class FeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_agent_config(Path("experiments/config/agent_conservative.toml"))

    def run_agent(self, values, proposals, policy=None):
        proxy = FakeProxy(values)
        provider = FakeProvider(proposals)
        trace = FakeTrace()
        ctx = RunContext(proxy=proxy, budget=Budget(), trace=trace, seed=1)
        opt = FeedbackRefinement(self.cfg, provider, feedback_policy=policy)
        result = opt.run("id", "AA", ctx)
        return result, proxy, provider, trace

    def test_target_and_acceptance(self):
        parent = scores(.3, .6, .7)
        self.assertEqual(choose_target(parent, self.cfg.harness.scoring), "solubility")
        self.assertEqual(accept_candidate(parent, scores(.4, .49, .7), "solubility"),
                         (False, "previously_passing_property_failed"))
        self.assertEqual(accept_candidate(parent, scores(.4, .6, .7), "solubility"),
                         (True, "target_improved"))
        self.assertTrue(accept_candidate(parent, scores(.5, .5, .5), "solubility")[0])

    def test_feedback_and_revisit_do_not_repredict(self):
        values = {"AA": scores(.8, .8, .8), "CA": scores(.8, .8, .85),
                  "DA": scores(.8, .8, .4)}
        result, proxy, provider, trace = self.run_agent(values, ["C", "C", "D"])
        self.assertEqual(proxy.calls, ["AA", "CA", "DA"])
        self.assertEqual(result.final_seq, "DA")
        self.assertEqual(result.stop_reason, "feasible")
        self.assertEqual(result.rounds, 2)
        self.assertIn('"candidate": "CA"', provider.prompts[1])
        self.assertIn('"hemolysis": 0.049', provider.prompts[1])
        self.assertIn('"reason": "revisited"', provider.prompts[2])
        self.assertEqual(trace.rows[-1]["candidate_seq"], "DA")

    def test_feasible_start_does_not_call_llm(self):
        result, proxy, provider, _ = self.run_agent({"AA": scores(.5, .5, .5)}, [])
        self.assertEqual(result.stop_reason, "feasible_at_start")
        self.assertEqual(proxy.calls, ["AA"])
        self.assertEqual(provider.prompts, [])

    def test_revisiting_accepted_ancestor_is_retried(self):
        values = {"AA": scores(.8, .8, .9), "CA": scores(.8, .8, .8),
                  "DA": scores(.8, .8, .4)}
        result, proxy, _, _ = self.run_agent(values, ["C", "A", "D"])
        self.assertEqual(proxy.calls, ["AA", "CA", "DA"])
        self.assertEqual(result.final_seq, "DA")

    def test_retries_are_bounded_and_not_evaluated(self):
        values = {"AA": scores(.8, .8, .8), "CA": scores(.8, .8, .9)}
        policy = FeedbackPolicy(max_proposal_attempts=2)
        result, proxy, provider, _ = self.run_agent(values, ["C", "C", "C"], policy)
        self.assertEqual(result.stop_reason, "proposal_attempts_exhausted")
        self.assertEqual(result.final_seq, "AA")
        self.assertEqual(proxy.calls, ["AA", "CA"])
        self.assertEqual(len(provider.prompts), 3)

    def test_stops_on_no_acceptable_progress(self):
        values = {"AA": scores(.8, .8, .8), "CA": scores(.8, .8, .9),
                  "DA": scores(.8, .8, .85)}
        result, _, _, _ = self.run_agent(values, ["C", "D"], FeedbackPolicy(no_improvement_patience=2))
        self.assertEqual(result.stop_reason, "no_acceptable_progress")
        self.assertEqual(result.final_seq, "AA")

    def test_other_predictors_are_rejected(self):
        cfg = replace(self.cfg, harness=replace(self.cfg.harness,
                      scoring=replace(self.cfg.harness.scoring, predictor="ours")))
        with self.assertRaises(ValueError):
            FeedbackRefinement(cfg)

    def test_runner_writes_valid_trace_and_manifest_without_overwrite(self):
        from experiments.feedback_refine import run as runner
        from experiments.harness.trace import read_trace

        proxy = FakeProxy({"AA": scores(.8, .8, .8), "CA": scores(.8, .8, .4)})
        provider = FakeProvider(["C"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(runner, "ROOT", root), \
                 patch.object(runner, "PredictorProxy", return_value=proxy), \
                 patch.object(runner.baseline, "build_provider", return_value=provider), \
                 patch.object(runner.baseline, "checkpoint_hashes", return_value={"fake": "test"}):
                result = runner.run(self.cfg, [("id", "AA")], exp_id="trial", policy=FeedbackPolicy())
                dest = root / "experiments" / "feedback_refine" / "runs" / "trial"
                self.assertEqual(result["rows"][0]["final_seq"], "CA")
                self.assertTrue(result["rows"][0]["final_feasible"])
                self.assertEqual(read_trace(dest / "trace.jsonl")[-1]["stop_reason"], "feasible")
                manifest = json.loads((dest / "manifest.json").read_text())
                self.assertEqual(manifest["config"]["method"], "feedback_refinement")
                self.assertEqual(manifest["llm_calls"], 1)
                with self.assertRaises(FileExistsError):
                    runner.run(self.cfg, [("id", "AA")], exp_id="trial", policy=FeedbackPolicy())


if __name__ == "__main__":
    unittest.main()
