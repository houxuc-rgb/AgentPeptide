"""Run the moving random-proposal control (no LLM, no provider, no recording).

Same proxy, scoring, trace and manifest machinery as experiments/feedback_refine/run.py.
The differences from that runner are only the ones the arm forces:

  * no Provider is built and no --mode/--replay-from exists: this arm makes zero LLM calls,
    so there is nothing to record or replay.  ``llm_calls`` in the manifest must be 0 and the
    runner asserts it.
  * the per-peptide RNG derivation is recorded in the manifest (CLAUDE.md constraint 3).
  * each row carries ``stop_detail``, which names ``neighbourhood_exhausted`` when the loop
    ran out of unevaluated neighbours rather than out of rounds or patience.

From the repository root, with AGENTP_HARNESS_CONFIG and AGENTP_RELEASED_DIR set:

    .venv/Scripts/python.exe -m experiments.feedback_refine.run_random_control \
        --sequence sol_11=SSSDS --exp-id rc_pilot5_s0 --seed 0

Outputs go to experiments/feedback_refine/runs/<exp-id>/ and never overwrite a prior
directory.  A failed run leaves a partial directory without a manifest; it is not a valid
experiment (same rule as run.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

from experiments.harness.budget import Budget
from experiments.harness.manifest import write_manifest
from experiments.harness.optimizers import agent as baseline
from experiments.harness.optimizers.base import RunContext
from experiments.harness.predictors import PredictorProxy
from experiments.harness.trace import TraceWriter
from experiments.feedback_refine.optimizer import FeedbackPolicy, feasible
from experiments.feedback_refine.random_control import RNG_DERIVATION, RandomProposalRefinement

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_starts(path):
    """[(seq_id, sequence)] from a starts file written by experiments/scripts/v1_select_starts.py.

    Added so a run's manifest can name the start set by CONTENT, not by a caller's argument list:
    a 73-element --sequence list is not checkable after the fact.  The identical loader and the
    identical two manifest keys are in run.py, so this does not make the two arms differ.
    """
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(s["seq_id"], s["sequence"]) for s in obj["starts"]]


def run(cfg, sequences, *, exp_id, policy, starts_file=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", exp_id):
        raise ValueError("exp_id must be a simple directory name")
    if not sequences or len({sid for sid, _ in sequences}) != len(sequences):
        raise ValueError("provide at least one sequence with unique IDs")
    baseline.assert_harness_config_active(cfg)
    run_dir = ROOT / "experiments" / "feedback_refine" / "runs" / exp_id
    run_dir.mkdir(parents=True, exist_ok=False)
    determinism = baseline.install_determinism(cfg.seed)
    budget = Budget(predictor_limit=cfg.predictor_limit)
    proxy = PredictorProxy(budget, run_dir / "predictions.sqlite", predictor=cfg.harness.scoring.predictor)
    results, details = [], {}
    try:
        with TraceWriter(run_dir / "trace.jsonl", exp_id, budget) as trace:
            for seq_id, seq in sequences:
                opt = RandomProposalRefinement(cfg, run_dir / "agent_events.jsonl",
                                               feedback_policy=policy)
                ctx = RunContext(proxy=proxy, budget=budget, trace=trace, seed=cfg.seed)
                results.append(opt.run(seq_id, seq, ctx))
                details[seq_id] = "neighbourhood_exhausted" if opt.exhausted else None
        if budget.llm_calls:
            raise AssertionError(f"{budget.llm_calls} LLM calls in a no-LLM arm")
        rows = [{"seq_id": r.seq_id, "start_seq": r.start_seq, "final_seq": r.final_seq,
                 "start_scores": r.start_scores, "final_scores": r.final_scores,
                 "final_feasible": feasible(r.final_scores), "stop_reason": r.stop_reason,
                 "stop_detail": details[r.seq_id],
                 "rounds": r.rounds, "n_candidates": r.n_candidates} for r in results]
        summary = {"exp_id": exp_id, "method": "random_proposal_control", "rows": rows}
        (run_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        config = cfg.manifest_dict()
        config.update({"method": "random_proposal_control", "feedback_policy": asdict(policy),
                       "starts_file": str(starts_file) if starts_file else None,
                       "starts_file_sha256": sha256_file(starts_file) if starts_file else None,
                       "n_starts": len(sequences),
                       "proposer_override": "uniform_without_replacement_over_unevaluated_"
                                            "single_substitution_neighbours_of_current_parent",
                       "proposer_sees": [],
                       "axes_shared_with_feedback_arm": ["target_selection:choose_target",
                                                         "acceptance:accept_candidate",
                                                         "patience", "max_evaluations",
                                                         "predictor", "hemolysis_scale",
                                                         "edit_types"],
                       "rng_derivation": RNG_DERIVATION,
                       "determinism": determinism, "seed_forwarded_to_api": None,
                       "llm_calls_expected": 0,
                       "method_source_sha256": hashlib.sha256(
                           Path(__file__).with_name("random_control.py").read_bytes()).hexdigest(),
                       "feedback_method_source_sha256": hashlib.sha256(
                           Path(__file__).with_name("optimizer.py").read_bytes()).hexdigest()})
        write_manifest(run_dir, exp_id=exp_id, config=config, seed=cfg.seed, budget=budget,
                       model_versions={"inner_llm_requested": None, "inner_llm_served": None,
                                       **proxy.model_versions}, repo=ROOT,
                       extra={"summary": summary, "predictor": cfg.harness.scoring.predictor,
                              "hemolysis_scale": cfg.harness.scoring.hemolysis_scale,
                              "checkpoint_sha256": baseline.checkpoint_hashes(cfg),
                              "predictor_calls_this_run": budget.predictor_calls,
                              "cache_hit_rate_this_run": budget.cache_hit_rate,
                              "notice": "Random-proposal control for the experimental "
                                        "feedback_refinement method. Not the submitted or "
                                        "preregistered baseline, and not an LLM arm."})
        return summary
    finally:
        proxy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="experiments/config/agent_conservative.toml")
    parser.add_argument("--sequence", action="append", metavar="ID=SEQUENCE")
    parser.add_argument("--starts-file", type=Path,
                        help="starts JSON (mutually exclusive with --sequence); its sha256 goes "
                             "into the manifest so the start set is identified by content")
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-evaluations", type=int, default=5)
    parser.add_argument("--max-proposal-attempts", type=int, default=3)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()
    if bool(args.sequence) == bool(args.starts_file):
        parser.error("give exactly one of --sequence or --starts-file")
    if args.starts_file:
        pairs = load_starts(args.starts_file)
    else:
        pairs = []
        for item in args.sequence:
            if "=" not in item or not all(item.split("=", 1)):
                parser.error("--sequence must be ID=SEQUENCE")
            pairs.append(tuple(item.split("=", 1)))
    cfg = replace(baseline.load_agent_config(args.config), seed=args.seed)
    policy = FeedbackPolicy(args.max_evaluations, args.max_proposal_attempts, args.patience)
    print(json.dumps(run(cfg, pairs, exp_id=args.exp_id, policy=policy,
                         starts_file=args.starts_file), indent=2))


if __name__ == "__main__":
    main()
