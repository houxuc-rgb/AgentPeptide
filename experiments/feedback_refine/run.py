"""Run the experimental method with the existing proxy, recorder and manifest."""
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
from experiments.feedback_refine.optimizer import FeedbackPolicy, FeedbackRefinement, feasible

ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def load_starts(path):
    """[(seq_id, sequence)] from a starts file written by experiments/scripts/v1_select_starts.py.

    Identical to run_random_control.load_starts, and the two manifest keys it feeds are identical
    too: the start set must be identified by CONTENT in both arms, or the arms differ in what
    their manifests can prove rather than only in the proposer.
    """
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(s["seq_id"], s["sequence"]) for s in obj["starts"]]


def run(cfg, sequences, *, exp_id, policy, mode="record", replay_from=None, starts_file=None):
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
    provider = None
    results = []
    try:
        provider = baseline.build_provider(cfg, run_dir, mode=mode, replay_from=replay_from)
        with TraceWriter(run_dir / "trace.jsonl", exp_id, budget) as trace:
            for seq_id, seq in sequences:
                opt = FeedbackRefinement(cfg, provider, run_dir / "agent_events.jsonl", feedback_policy=policy)
                ctx = RunContext(proxy=proxy, budget=budget, trace=trace, seed=cfg.seed)
                results.append(opt.run(seq_id, seq, ctx))
        rows = [{"seq_id": r.seq_id, "start_seq": r.start_seq, "final_seq": r.final_seq,
                 "start_scores": r.start_scores, "final_scores": r.final_scores,
                 "final_feasible": feasible(r.final_scores), "stop_reason": r.stop_reason,
                 "rounds": r.rounds, "n_candidates": r.n_candidates} for r in results]
        summary = {"exp_id": exp_id, "method": "feedback_refinement", "mode": mode, "rows": rows}
        (run_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        served = sorted({e["model_served"] for r in results for e in r.events
                         if e.get("event") == "llm_call" and e.get("model_served")})
        config = cfg.manifest_dict()
        config.update({"method": "feedback_refinement", "feedback_policy": asdict(policy),
                       "starts_file": str(starts_file) if starts_file else None,
                       "starts_file_sha256": sha256_file(starts_file) if starts_file else None,
                       "n_starts": len(sequences),
                       "mode": mode, "determinism": determinism, "seed_forwarded_to_api": cfg.seed,
                       "method_source_sha256": hashlib.sha256(Path(__file__).with_name("optimizer.py").read_bytes()).hexdigest()})
        write_manifest(run_dir, exp_id=exp_id, config=config, seed=cfg.seed, budget=budget,
                       model_versions={"inner_llm_requested": cfg.provider.inner_model,
                                       "inner_llm_served": ",".join(served) or None,
                                       **proxy.model_versions}, repo=ROOT,
                       extra={"summary": summary, "predictor": cfg.harness.scoring.predictor,
                              "hemolysis_scale": cfg.harness.scoring.hemolysis_scale,
                              "checkpoint_sha256": baseline.checkpoint_hashes(cfg),
                              "predictor_calls_this_run": budget.predictor_calls,
                              "cache_hit_rate_this_run": budget.cache_hit_rate,
                              "notice": "Experimental new method; not the submitted or preregistered baseline."})
        return summary
    finally:
        if provider is not None:
            provider.close()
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
    parser.add_argument("--score-blind", action="store_true",
                        help="#4 ablation: remove the numeric predictor output from what the "
                             "controller sees. The acceptance rule, the stopping rule, the "
                             "target choice, the cap, the parser and the retry policy are "
                             "unchanged and still use the predictor; only the controller is "
                             "blinded. Recorded in the manifest under feedback_policy.")
    parser.add_argument("--mode", choices=("record", "replay"), default="record")
    parser.add_argument("--replay-from", type=Path)
    args = parser.parse_args()
    if args.mode == "replay" and args.replay_from is None:
        parser.error("--replay-from is required in replay mode")
    if args.mode == "record" and args.replay_from is not None:
        parser.error("--replay-from is only valid in replay mode")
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
    policy = FeedbackPolicy(args.max_evaluations, args.max_proposal_attempts, args.patience,
                            args.score_blind)
    print(json.dumps(run(cfg, pairs, exp_id=args.exp_id, policy=policy,
                         mode=args.mode, replay_from=args.replay_from,
                         starts_file=args.starts_file), indent=2))


if __name__ == "__main__":
    main()
