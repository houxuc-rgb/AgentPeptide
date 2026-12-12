"""Enumerate and score the full single-substitution neighbourhood of each v1.0 start.

Scope: the 73 starts in data/starts_v1_73.json, under the v1.0 released predictor.  Produces the
base neighbourhood feasible rate (the denominator every proposer arm is judged against) and the
per-introduced-residue table.

NOT a reuse of experiments/runs/neighbourhood_recheck_117__*/neighbours.jsonl: those scores came
from the v2.0 checkpoints on the v2.0-infeasible 117 starts.  Neither the predictor nor the start
set is the same, so nothing there is comparable and nothing is read from it.

Every prediction goes through PredictorProxy (CLAUDE.md constraint 1); S, thresholds and
feasibility come only from scoring.py (constraint 2); the neighbour set comes only from
optimizers/es.py::enumerate_substitutions, so "neighbourhood" has one definition in this repo.
Deterministic (exhaustive, no sampling); the seed is still recorded (constraint 3).

Usage (repo root):
    $env:AGENTP_HARNESS_CONFIG = 'experiments/config/harness_released.toml'
    $env:AGENTP_RELEASED_DIR   = 'F:\\google_download\\checkpoints_v1'
    .venv/Scripts/python.exe -m experiments.scripts.v1_enumerate_starts_neighbourhoods
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_RELEASED = ROOT / "experiments" / "config" / "harness_released.toml"
STARTS = ROOT / "data" / "starts_v1_73.json"
CACHE = ROOT / "experiments" / "cache" / "predictions_released_v1.sqlite"
EXPECT_STARTS_SHA = "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039"
EXPECT_HARNESS_SHA = "1c31621c024e20b0394388d12ba99518d367cc8da0f16bf262c555376bff54ac"

# Reference only, from a non-proxy script (read-only audit).  Printed next to the measured values;
# never substituted for them and never used to decide anything.
REF_POOLED, REF_PER_START = 0.208, 0.219

os.environ.setdefault("AGENTP_HARNESS_CONFIG", str(CONFIG_RELEASED))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N starts")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    got = sha256_file(CONFIG_RELEASED)
    if got != EXPECT_HARNESS_SHA:
        sys.exit(f"STOP: harness config sha256 {got} != pinned {EXPECT_HARNESS_SHA}")
    starts_sha = sha256_file(STARTS)
    if starts_sha != EXPECT_STARTS_SHA:
        sys.exit(f"STOP: starts sha256 {starts_sha} != expected {EXPECT_STARTS_SHA}")

    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.checkpoints import verify
    from experiments.harness.config import load_config
    from experiments.harness.manifest import unique_run_dir, write_manifest
    from experiments.harness.optimizers.es import enumerate_substitutions
    from experiments.harness.predictors import PROPERTIES, PredictorProxy

    cfg = load_config(CONFIG_RELEASED)
    for nm, g, w in (("predictor", cfg.scoring.predictor, "released"),
                     ("hemolysis_scale", cfg.scoring.hemolysis_scale, "prob"),
                     ("scoring.PREDICTOR", scoring.PREDICTOR, "released"),
                     ("scoring.HEMOLYSIS_SCALE", scoring.HEMOLYSIS_SCALE, "prob")):
        if g != w:
            sys.exit(f"STOP: {nm} is {g!r}, expected {w!r}")

    starts = json.loads(STARTS.read_text(encoding="utf-8"))["starts"]
    if args.limit:
        starts = starts[: args.limit]

    ckpt_sha = verify("released")
    budget = Budget()
    px = PredictorProxy(budget, CACHE, batch_size=args.batch)
    run_dir = unique_run_dir(ROOT / "experiments" / "runs", "v1_neighbourhoods_73")
    run_dir.mkdir(parents=True, exist_ok=True)
    print("run dir:", run_dir)
    print("checkpoint dir:", px.active_dir)
    print("model_versions:", json.dumps(px.model_versions))
    print("starts:", len(starts), "sha256:", starts_sha)

    budget.start()
    rows, per_start = [], []
    nb = open(run_dir / "neighbours.jsonl", "w", encoding="utf-8")
    try:
        for i, s in enumerate(starts, 1):
            sid, start = s["seq_id"], s["sequence"].strip().upper()
            start_rec = scoring.score_record(px.predict([start], PROPERTIES)[start])
            cands = enumerate_substitutions(start)
            seqs = [c.sequence for c in cands]
            scored = {}
            for j in range(0, len(seqs), args.chunk):
                part = seqs[j: j + args.chunk]
                pred = px.predict(part, PROPERTIES)
                for q in part:
                    scored[q] = scoring.score_record(pred[q])
            n_feas = 0
            for c in cands:
                sc = scored[c.sequence]
                f = scoring.is_feasible(sc["solubility"], sc["nonfouling"], sc["hemolysis"])
                n_feas += bool(f)
                rec = {"seq_id": sid, "pool": s["pool"], "start_seq": start,
                       "neighbour": c.sequence, "position": c.edit.position,
                       "from": c.edit.from_, "to": c.edit.to,
                       "solubility": sc["solubility"], "nonfouling": sc["nonfouling"],
                       "hemolysis": sc["hemolysis"], "S": sc["S"], "feasible": f,
                       "d_hemolysis": sc["hemolysis"] - start_rec["hemolysis"],
                       "d_solubility": sc["solubility"] - start_rec["solubility"],
                       "d_nonfouling": sc["nonfouling"] - start_rec["nonfouling"],
                       "d_S": sc["S"] - start_rec["S"]}
                rows.append(rec)
                nb.write(json.dumps(rec) + "\n")
            per_start.append({"seq_id": sid, "pool": s["pool"], "start_seq": start,
                              "length": len(start), "start_S": start_rec["S"],
                              "start_hemolysis": start_rec["hemolysis"],
                              "start_feasible": scoring.is_feasible(
                                  start_rec["solubility"], start_rec["nonfouling"],
                                  start_rec["hemolysis"]),
                              "n_neighbours": len(cands), "n_feasible_neighbours": n_feas,
                              "feasible_fraction": n_feas / len(cands)})
            if i % 10 == 0 or i == len(starts):
                print("  %3d/%d  %-9s n=%-4d f=%-4d  fwd=%d cache=%d  %.0fs"
                      % (i, len(starts), sid, len(cands), n_feas,
                         budget.predictor_calls, budget.cache_hits, budget.wall_clock_s), flush=True)
    finally:
        nb.close()
        budget.stop()

    n_tot = sum(p["n_neighbours"] for p in per_start)
    n_feas = sum(p["n_feasible_neighbours"] for p in per_start)
    pooled = n_feas / n_tot
    permean = statistics.mean(p["feasible_fraction"] for p in per_start)

    # ---- per introduced residue.  Grouped by the residue SUBSTITUTED IN; a neighbour whose
    # start residue already equals that residue does not exist (enumerate_substitutions skips
    # aa == old), so every row here is a real mutation and n differs between residues.
    AA = "ACDEFGHIKLMNPQRSTVWY"
    table = []
    for aa in AA:
        grp = [r for r in rows if r["to"] == aa]
        table.append({"residue": aa, "n": len(grp),
                      "mean_delta_hemolysis": statistics.mean(r["d_hemolysis"] for r in grp),
                      "mean_delta_solubility": statistics.mean(r["d_solubility"] for r in grp),
                      "mean_delta_nonfouling": statistics.mean(r["d_nonfouling"] for r in grp),
                      "mean_delta_S": statistics.mean(r["d_S"] for r in grp),
                      "feasible_fraction": sum(r["feasible"] for r in grp) / len(grp),
                      "fraction_hemolysis_down": sum(r["d_hemolysis"] < 0 for r in grp) / len(grp)})
    by_dhem = sorted(table, key=lambda t: t["mean_delta_hemolysis"])
    by_feas = sorted(table, key=lambda t: -t["feasible_fraction"])
    for rank, t in enumerate(by_dhem, 1):
        t["rank_by_mean_delta_hemolysis_ascending"] = rank
    for rank, t in enumerate(by_feas, 1):
        t["rank_by_feasible_fraction_descending"] = rank

    summary = {
        "n_starts": len(per_start), "n_neighbours_total": n_tot,
        "n_feasible_neighbours_total": n_feas,
        "base_neighbourhood_feasible_rate_pooled": pooled,
        "base_neighbourhood_feasible_rate_per_start_mean": permean,
        "base_rate_per_start_median": statistics.median(p["feasible_fraction"] for p in per_start),
        "base_rate_per_start_sd": statistics.stdev(p["feasible_fraction"] for p in per_start),
        "reference_non_proxy": {"pooled": REF_POOLED, "per_start": REF_PER_START,
                                "source": "D:\\revision\\peptidebert_readonly_audit "
                                          "(v1_random_5draws_10seeds); reference only"},
        "delta_vs_reference_pp": {"pooled": 100 * (pooled - REF_POOLED),
                                  "per_start": 100 * (permean - REF_PER_START)},
        "starts_all_infeasible": all(not p["start_feasible"] for p in per_start),
        "residue_table": table,
        "rank_by_mean_delta_hemolysis_ascending": [t["residue"] for t in by_dhem],
        "rank_by_feasible_fraction_descending": [t["residue"] for t in by_feas],
    }

    json.dump({"summary": summary, "per_start": per_start},
              open(run_dir / "results.json", "w", encoding="utf-8"), indent=1)
    with open(run_dir / "residue_table.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    with open(run_dir / "per_start.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_start[0].keys()))
        w.writeheader()
        w.writerows(per_start)

    write_manifest(
        run_dir, exp_id=run_dir.name,
        config={"task": "full single-substitution neighbourhood of each v1.0 start",
                "harness_config_path": str(CONFIG_RELEASED), "harness_config_sha256": got,
                "starts_file": str(STARTS), "starts_file_sha256": starts_sha,
                "checkpoint_sha256": ckpt_sha, "checkpoint_dir": str(px.active_dir),
                "checkpoint_layouts": dict(getattr(px._backend_fn(), "checkpoint_layouts", {})),
                "predictor": cfg.scoring.predictor,
                "hemolysis_scale": cfg.scoring.hemolysis_scale,
                "thresholds_harness_units": {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN,
                                             "hem_max": scoring.HEM_MAX},
                "neighbour_definition": "experiments.harness.optimizers.es.enumerate_substitutions "
                                        "(L*19, position-major, alphabetical)",
                "reused_prior_enumeration": False,
                "not_reused": "experiments/runs/neighbourhood_recheck_117__* (v2.0 weights, "
                              "v2.0 start set)",
                "batch_size": args.batch, "chunk": args.chunk, "cache_path": str(CACHE)},
        seed=args.seed, budget=budget, model_versions=px.model_versions, repo=ROOT,
        extra={"summary": summary, "checkpoint_sha256": ckpt_sha,
               "starts_file_sha256": starts_sha,
               "predictor_calls_this_run": budget.predictor_calls,
               "cache_hit_rate_this_run": budget.cache_hit_rate})
    px.close()

    print("\nstarts %d   neighbours %d   feasible %d" % (len(per_start), n_tot, n_feas))
    print("base rate pooled          %.4f   (non-proxy reference %.3f, delta %+.2f pp)"
          % (pooled, REF_POOLED, 100 * (pooled - REF_POOLED)))
    print("base rate per-start mean  %.4f   (non-proxy reference %.3f, delta %+.2f pp)"
          % (permean, REF_PER_START, 100 * (permean - REF_PER_START)))
    print("all 73 starts infeasible: %s" % summary["starts_all_infeasible"])
    print("forwards %d   cache_hits %d   wall %.0fs"
          % (budget.predictor_calls, budget.cache_hits, budget.wall_clock_s))
    print("\nres   n     mean_dHem   mean_dS    feas_frac  rank_dHem  rank_feas")
    for t in by_dhem:
        print("%s  %5d   %+.4f   %+.4f    %.4f     %2d        %2d"
              % (t["residue"], t["n"], t["mean_delta_hemolysis"], t["mean_delta_S"],
                 t["feasible_fraction"], t["rank_by_mean_delta_hemolysis_ascending"],
                 t["rank_by_feasible_fraction_descending"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
