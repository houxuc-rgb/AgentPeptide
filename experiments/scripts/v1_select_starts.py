"""Select the v1.0 infeasible starts from the 300-peptide benchmark_V1 pool.

WHY THIS EXISTS (gate 3, user 2026-11-27)
-----------------------------------------
Switching the in-loop predictor from PeptideBERT v2.0 to v1.0 invalidates the start set.  The
117 starts used so far are the ones that fail under v2.0; under v1.0 a different, mostly
disjoint set fails (23 of 117 in common -- read-only audit, 2026-11-26).  Every downstream v1
run takes its starts from the file this script writes, and records that file's sha256.

The read-only audit under D:\\revision\\peptidebert_readonly_audit already contains a v1 start
classification, and it is NOT used here: it was produced by a standalone script outside
PredictorProxy.  These are paper numbers, so the selection is recomputed through the proxy with
the thresholds taken from scoring.py.  The audit stays a cross-check only.

WHAT IS AND IS NOT DECIDED HERE
-------------------------------
Nothing about the rule.  "Infeasible" is ``not scoring.is_feasible(...)`` and the thresholds come
from the active harness config (CLAUDE.md constraint 2).  The expected shape of the answer -- 73
starts, hem 49 / nf 16 / sol 8 -- is asserted at the END, after the file is written, and a
mismatch is reported as a STOP.  It is never used to steer the selection, and no threshold is
touched to reach it.  If the counts disagree, the written file is still the honest output of the
rule and the disagreement is the finding.

Usage (repo root, v1 checkpoints):
    $env:AGENTP_RELEASED_DIR = 'F:\\google_download\\checkpoints_v1'
    .venv/Scripts/python.exe -m experiments.scripts.v1_select_starts
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
CONFIG_RELEASED = ROOT / "experiments" / "config" / "harness_released.toml"
DATA_DIR = ROOT / "data" / "benchmark_V1"
OUT_FILE = ROOT / "data" / "starts_v1_73.json"
CACHE = ROOT / "experiments" / "cache" / "predictions_released_v1.sqlite"
POOLS = ("sol", "nf", "hem")

# Expected shape, stated BEFORE the run so it cannot be back-fitted.  From the read-only audit.
EXPECT_N = 73
EXPECT_BY_POOL = {"hem": 49, "nf": 16, "sol": 8}

# scoring.py and predictors.py bind the config at import time: set it before importing them.
os.environ["AGENTP_HARNESS_CONFIG"] = str(CONFIG_RELEASED)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_inputs() -> Dict[str, str]:
    """The three origin files must match data/benchmark_V1/SHA256SUMS.  Returns {name: sha256}."""
    parts = (DATA_DIR / "SHA256SUMS").read_text(encoding="utf-8").split()
    want = {parts[i + 1]: parts[i] for i in range(0, len(parts), 2)}
    got, bad = {}, []
    for name in sorted(want):
        h = sha256_file(DATA_DIR / name)
        got[name] = h
        if h != want[name]:
            bad.append(f"{name}: recorded {want[name]}, actual {h}")
    if bad:
        sys.exit("STOP: SHA256SUMS mismatch on the origin files:\n  " + "\n  ".join(bad))
    if len(got) != 3:
        sys.exit(f"STOP: expected 3 origin files in SHA256SUMS, found {len(got)}")
    return got


def load_pool() -> List[dict]:
    rows = []
    for pool in POOLS:
        for r in json.load(open(DATA_DIR / f"sampled_{pool}.json", encoding="utf-8")):
            rows.append({"seq_id": f"{pool}_{r['idx']}", "pool": pool, "idx": r["idx"],
                         "sequence": r["sequence"], "length": r["length"]})
    return rows


def main() -> int:
    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.checkpoints import verify
    from experiments.harness.config import load_config
    from experiments.harness.manifest import unique_run_dir, write_manifest
    from experiments.harness.predictors import PredictorProxy

    cfg = load_config(CONFIG_RELEASED)
    for name, got, want in (("predictor", cfg.scoring.predictor, "released"),
                            ("hemolysis_scale", cfg.scoring.hemolysis_scale, "prob"),
                            ("scoring.PREDICTOR", scoring.PREDICTOR, "released"),
                            ("scoring.HEMOLYSIS_SCALE", scoring.HEMOLYSIS_SCALE, "prob")):
        if got != want:
            sys.exit(f"STOP: {name} is {got!r}, expected {want!r}")

    if OUT_FILE.exists():
        sys.exit(f"STOP: {OUT_FILE} already exists; it is an input to later runs and is never "
                 f"rewritten in place.  Move it aside first.")

    input_hashes = verify_inputs()
    rows = load_pool()
    if len(rows) != 300:
        sys.exit(f"STOP: expected 300 pool sequences, got {len(rows)}")

    ckpt_sha = verify("released")      # 9 files; raises on any mismatch.  Directory from AGENTP_RELEASED_DIR.
    if len(ckpt_sha) != 9:
        sys.exit(f"STOP: expected 9 released checkpoint files, got {len(ckpt_sha)}")

    budget = Budget()
    px = PredictorProxy(budget, CACHE)
    if px.predictor != "released":
        sys.exit(f"STOP: proxy predictor is {px.predictor!r}")
    run_dir = unique_run_dir(ROOT / "experiments" / "runs", "v1_select_starts_pool300")
    run_dir.mkdir(parents=True, exist_ok=True)
    print("run dir:", run_dir)
    print("checkpoint dir:", px.active_dir)
    print("model_versions:", json.dumps(px.model_versions))

    budget.start()
    pred = px.predict([r["sequence"] for r in rows])
    budget.stop()
    layouts = dict(getattr(px._backend_fn(), "checkpoint_layouts", {}))

    for r in rows:
        p = pred[r["sequence"].strip().upper()]
        r["solubility"] = p["solubility"]
        r["nonfouling"] = p["nonfouling"]
        r["hemolysis"] = p["hemolysis"]
        r["S"] = scoring.composite_score(p["solubility"], p["nonfouling"], p["hemolysis"])
        r["failing"] = scoring.failing_properties(p["solubility"], p["nonfouling"], p["hemolysis"])
        r["feasible"] = scoring.is_feasible(p["solubility"], p["nonfouling"], p["hemolysis"])

    starts = [r for r in rows if not r["feasible"]]
    starts.sort(key=lambda r: (r["pool"], r["idx"]))
    by_pool = {p: sum(1 for r in starts if r["pool"] == p) for p in POOLS}

    payload = {
        "purpose": "starts for every v1.0 in-loop-predictor run: the benchmark_V1 pool members "
                   "that fail at least one of the three properties under PeptideBERT v1.0",
        "selection_rule": "not experiments.harness.scoring.is_feasible(p_sol, p_nf, p_hem)",
        "predictor": cfg.scoring.predictor,
        "hemolysis_scale": cfg.scoring.hemolysis_scale,
        "thresholds_harness_units": {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN,
                                     "hem_max": scoring.HEM_MAX},
        "thresholds_p_units": {"sol_min_p": cfg.scoring.sol_min_p, "nf_min_p": cfg.scoring.nf_min_p,
                               "hem_max_p": cfg.scoring.hem_max_p},
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_dir": str(px.active_dir),
        "checkpoint_layouts": layouts,
        "model_versions": px.model_versions,
        "pool_source": {"dir": str(DATA_DIR), "file_sha256": input_hashes, "n_pool": len(rows)},
        "n_starts": len(starts),
        "n_by_pool": by_pool,
        "n_feasible_at_start": sum(1 for r in rows if r["feasible"]),
        "failing_pattern_counts": {},
        "starts": [{"seq_id": r["seq_id"], "pool": r["pool"], "idx": r["idx"],
                    "sequence": r["sequence"], "length": r["length"],
                    "solubility": r["solubility"], "nonfouling": r["nonfouling"],
                    "hemolysis": r["hemolysis"], "S": r["S"], "failing": r["failing"]}
                   for r in starts],
    }
    pat: Dict[str, int] = {}
    for r in starts:
        k = ",".join(r["failing"])
        pat[k] = pat.get(k, 0) + 1
    payload["failing_pattern_counts"] = dict(sorted(pat.items()))

    blob = json.dumps(payload, indent=1).encode("utf-8")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_bytes(blob)
    (run_dir / "starts_v1_73.json").write_bytes(blob)          # the run's own copy of its output
    out_sha = sha256_bytes(blob)

    # full 300-row table, so the selection is checkable without re-running the predictor
    with open(run_dir / "pool300_v1_scores.csv", "w", encoding="utf-8", newline="") as f:
        import csv as _csv
        w = _csv.writer(f)
        w.writerow(["seq_id", "pool", "idx", "sequence", "length", "solubility", "nonfouling",
                    "hemolysis", "S", "feasible", "failing"])
        for r in sorted(rows, key=lambda x: (x["pool"], x["idx"])):
            w.writerow([r["seq_id"], r["pool"], r["idx"], r["sequence"], r["length"],
                        r["solubility"], r["nonfouling"], r["hemolysis"], r["S"],
                        r["feasible"], "|".join(r["failing"])])

    summary = {"n_pool": len(rows), "n_starts": len(starts), "n_by_pool": by_pool,
               "failing_pattern_counts": payload["failing_pattern_counts"],
               "starts_file": str(OUT_FILE), "starts_file_sha256": out_sha,
               "expected_n": EXPECT_N, "expected_by_pool": EXPECT_BY_POOL}
    json.dump(summary, open(run_dir / "results.json", "w", encoding="utf-8"), indent=1)

    write_manifest(
        run_dir, exp_id=run_dir.name,
        config={"task": "select v1.0-infeasible starts from the benchmark_V1 300 pool",
                "harness_config_path": str(CONFIG_RELEASED),
                "harness_config_sha256": sha256_file(CONFIG_RELEASED),
                "predictor": cfg.scoring.predictor,
                "hemolysis_scale": cfg.scoring.hemolysis_scale,
                "thresholds_harness_units": payload["thresholds_harness_units"],
                "selection_rule": payload["selection_rule"],
                "pool_source": payload["pool_source"],
                "checkpoint_sha256": ckpt_sha,
                "checkpoint_dir": str(px.active_dir),
                "checkpoint_layouts": layouts,
                "starts_file": str(OUT_FILE),
                "starts_file_sha256": out_sha,
                "cache_path": str(CACHE)},
        seed=0, budget=budget, model_versions=px.model_versions, repo=ROOT,
        extra={"summary": summary,
               "checkpoint_sha256": ckpt_sha,
               "starts_file_sha256": out_sha,
               "audit_crosscheck": "NOT used for selection; "
                                   "D:\\revision\\peptidebert_readonly_audit is reference only",
               "predictor_calls_this_run": budget.predictor_calls,
               "cache_hit_rate_this_run": budget.cache_hit_rate})
    px.close()

    print("\nn_pool                 %d" % len(rows))
    print("n_feasible_at_start    %d" % payload["n_feasible_at_start"])
    print("n_starts (infeasible)  %d   expected %d" % (len(starts), EXPECT_N))
    print("by pool                %s   expected %s" % (by_pool, EXPECT_BY_POOL))
    print("failing patterns       %s" % payload["failing_pattern_counts"])
    print("forwards %d   cache_hits %d   wall %.1fs"
          % (budget.predictor_calls, budget.cache_hits, budget.wall_clock_s))
    print("\nstarts file      %s" % OUT_FILE)
    print("starts sha256    %s" % out_sha)

    problems = []
    if len(starts) != EXPECT_N:
        problems.append(f"n_starts {len(starts)} != expected {EXPECT_N}")
    if by_pool != EXPECT_BY_POOL:
        problems.append(f"by_pool {by_pool} != expected {EXPECT_BY_POOL}")
    if problems:
        print("\nSTOP: the selection does not match the expected shape.  The file above is the "
              "honest output of the rule and has NOT been adjusted; thresholds were not touched.")
        for p in problems:
            print("   " + p)
        return 3
    print("\nGATE 3 PASS: 73 starts, hem 49 / nf 16 / sol 8, selection rule untouched.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
