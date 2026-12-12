"""SUPERSEDED (A4, 2026-11-28). Kept for provenance; do not use for new results.

    Superseded by: experiments/analysis/sweep_thresholds_c3.py

This script moves a single monotone dial t through all three properties at
once, using the convention ``sol >= t AND nf >= t AND hem <= 1 - t``. The paper
does NOT use that convention: it uses the PER-PROPERTY convention, in which one
boundary moves while the other two stay at 0.5. Three conventions now coexist
in this repo (``hem <= 1 - t`` here, ``hem <= t`` in
experiments/analysis/threshold_sweep.py, and the per-property one the paper
adopts) and they COINCIDE ONLY AT t = 0.50, diverging everywhere else.

Therefore: only this script's outputs at the pre-registered 0.50 boundary are
quotable. Every other grid point is an artifact of a retired convention. Note
that experiments/scripts/threshold_scan_aggressive_space.py imports CAP,
THRESHOLDS and ``passes`` from here, so the same restriction applies to its
outputs (AUDIT 49, 52).

Nothing about what this script computes has been changed; this is a marker only.

Threshold scan, two layers, reported separately (C3 + task-difficulty context).

    .venv/Scripts/python.exe -m experiments.scripts.threshold_scan_two_layer

Read-only: it re-judges SCORES THAT ALREADY EXIST and makes no predictor call, so it adds
no GPU cost and cannot alter any stored result.

Threshold convention, used in both layers and stated in the output
-----------------------------------------------------------------
At threshold ``t`` a sequence passes iff

    solubility >= t  AND  nonfouling >= t  AND  hemolysis <= 1 - t

i.e. every property must clear ``t`` in its own favourable direction.  At t = 0.50 this is
exactly ``scoring.is_feasible`` under harness_released.toml (0.5 / 0.5 / 0.5), which the
script ASSERTS rather than assumes: layer 1 at t = 0.50 must reproduce the 73 starts and
their hem 49 / nf 16 / sol 8 composition, and layer 2 at t = 0.50 must reproduce the
pooled base rate 0.207993.  If either fails the scan aborts instead of printing a sweep
whose anchor does not match the pre-registered configuration.

The two layers answer different questions and must not be mixed
---------------------------------------------------------------
LAYER 1 (task size, 300 peptides, source: the gate-3 PredictorProxy rescore of the
benchmark_V1 pool).  "At standard t, how many of the 300 need rescuing?"  This is the
real task at t, and it is the layer that answers C3.

LAYER 2 (task difficulty, the SAME 73 peptides, source: the enumerated
single-substitution neighbourhood).  "Holding the start set fixed, how much harder does
a higher standard make the search?"  It is NOT the task at t -- at t > 0.5 the real task
has more starts (layer 1) -- and no sentence may read it as such.

Neither layer extrapolates the LLM arm.  The loop's acceptance and stopping both consult
the 0.5 rule, so a different threshold changes the whole trajectory and the arm would
have to be re-run.  The scan is only for choosing a working point.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_RELEASED = ROOT / "experiments/config/harness_released.toml"
POOL300 = ROOT / "experiments/runs/v1_select_starts_pool300__20261127T035320Z/pool300_v1_scores.csv"
NEIGH_RUN = ROOT / "experiments/runs/v1_neighbourhoods_73__20261127T041737Z"
STARTS = ROOT / "data/starts_v1_73.json"

EXPECT_HARNESS_SHA = "1c31621c024e20b0394388d12ba99518d367cc8da0f16bf262c555376bff54ac"
EXPECT_STARTS_SHA = "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039"
EXPECT_T050 = {"n_failing": 73, "by_pool": {"hem": 49, "nf": 16, "sol": 8},
               "pooled_base_rate": 0.207992629275596}

THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)
CAP = 5


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def passes(sol: float, nf: float, hem: float, t: float) -> bool:
    return sol >= t and nf >= t and hem <= 1.0 - t


def failing_props(sol: float, nf: float, hem: float, t: float):
    out = []
    if sol < t:
        out.append("solubility")
    if nf < t:
        out.append("nonfouling")
    if hem > 1.0 - t:
        out.append("hemolysis")
    return out


def layer1(rows, starts_ids):
    """The real task at each t: which of the 300 do not meet the standard."""
    out, prev = [], None
    base_set = None
    for t in THRESHOLDS:
        failing = [r for r in rows
                   if not passes(float(r["solubility"]), float(r["nonfouling"]),
                                 float(r["hemolysis"]), t)]
        ids = {r["seq_id"] for r in failing}
        rec = {
            "t": t, "n_failing": len(ids),
            "by_pool": dict(sorted(Counter(r["pool"] for r in failing).items())),
            "failing_pattern": dict(sorted(Counter(
                ",".join(failing_props(float(r["solubility"]), float(r["nonfouling"]),
                                       float(r["hemolysis"]), t)) for r in failing).items())),
            "new_vs_previous_t": sorted(ids - prev) if prev is not None else [],
            "n_new_vs_previous_t": len(ids - prev) if prev is not None else 0,
        }
        if base_set is None:
            base_set = ids
        rec["superset_of_73"] = starts_ids <= ids
        rec["n_new_vs_0_50"] = len(ids - base_set)
        rec["new_vs_0_50_by_pool"] = dict(sorted(Counter(
            r["pool"] for r in failing if r["seq_id"] not in base_set).items()))
        out.append(rec)
        prev = ids
    return out


def layer2(by_start):
    """Task difficulty on the fixed 73: the distance-1 neighbourhood re-judged at each t."""
    out = []
    for t in THRESHOLDS:
        per_start, n_tot, n_feas, ceiling = [], 0, 0, 0
        exp_cap_per_start = 0.0
        for sid, rows in by_start.items():
            f = sum(1 for r in rows
                    if passes(r["solubility"], r["nonfouling"], r["hemolysis"], t))
            n_tot += len(rows)
            n_feas += f
            p = f / len(rows)
            per_start.append({"seq_id": sid, "n": len(rows), "f": f, "p": p})
            ceiling += bool(f)
            exp_cap_per_start += 1.0 - (1.0 - p) ** CAP
        counts = sorted(x["f"] for x in per_start)
        pooled = n_feas / n_tot
        out.append({
            "t": t, "pooled_base_rate": pooled,
            "per_start_base_rate_mean": statistics.mean(x["p"] for x in per_start),
            "per_start_base_rate_median": statistics.median(x["p"] for x in per_start),
            "per_start_base_rate_sd": statistics.pstdev(x["p"] for x in per_start),
            "starts_with_at_least_one": ceiling, "n_starts": len(per_start),
            "exhaustive_distance1_ceiling": f"{ceiling}/{len(per_start)}",
            "feasible_neighbours_median": statistics.median(counts),
            "feasible_neighbours_mean": statistics.mean(counts),
            "feasible_neighbours_min": counts[0], "feasible_neighbours_max": counts[-1],
            "feasible_neighbours_quartiles": [counts[len(counts) // 4],
                                              statistics.median(counts),
                                              counts[(3 * len(counts)) // 4]],
            "starts_with_zero": sum(1 for c in counts if c == 0),
            # closed form, WITH replacement, as asked: per-start 1-(1-p_i)^5 summed, and the
            # cruder pooled-p version.  The per-start sum is the faithful one; the pooled one
            # ignores that p varies a lot between starts.
            "random_cap5_expected_per_start_sum": exp_cap_per_start,
            "random_cap5_expected_pooled_p": len(per_start) * (1.0 - (1.0 - pooled) ** CAP),
            "n_neighbours_pooled": n_tot,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="run directory (default: a timestamped one)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    got = sha256_file(CONFIG_RELEASED)
    if got != EXPECT_HARNESS_SHA:
        sys.exit(f"STOP: harness config sha256 {got} != pinned {EXPECT_HARNESS_SHA}")
    starts_sha = sha256_file(STARTS)
    if starts_sha != EXPECT_STARTS_SHA:
        sys.exit(f"STOP: starts sha256 {starts_sha} != expected {EXPECT_STARTS_SHA}")

    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.manifest import unique_run_dir, write_manifest

    # The anchor must be the active configuration, not a literal in this file.
    if (scoring.SOL_MIN, scoring.NF_MIN, scoring.HEM_MAX) != (0.5, 0.5, 0.5):
        sys.exit(f"STOP: active thresholds are {scoring.SOL_MIN}/{scoring.NF_MIN}/"
                 f"{scoring.HEM_MAX}; this scan's t=0.50 anchor assumes 0.5/0.5/0.5")

    rows = list(csv.DictReader(POOL300.open(encoding="utf-8")))
    if len(rows) != 300:
        sys.exit(f"STOP: expected 300 scored peptides, got {len(rows)}")
    starts_ids = {s["seq_id"] for s in
                  json.loads(STARTS.read_text(encoding="utf-8"))["starts"]}

    by_start: dict[str, list[dict]] = {}
    for line in (NEIGH_RUN / "neighbours.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if not all(isinstance(r.get(k), float) for k in
                   ("solubility", "nonfouling", "hemolysis")):
            sys.exit("STOP: the enumeration does not carry raw per-property scores for every "
                     "row, only a judged boolean. A threshold scan is impossible from it; "
                     "report and do NOT re-enumerate.")
        by_start.setdefault(r["seq_id"], []).append(r)
    if set(by_start) != starts_ids:
        sys.exit(f"STOP: enumeration covers {len(by_start)} starts, starts file has "
                 f"{len(starts_ids)}")

    l1 = layer1(rows, starts_ids)
    l2 = layer2(by_start)

    # --- anchors: t = 0.50 must reproduce the pre-registered configuration exactly
    a0 = l1[0]
    if (a0["n_failing"], a0["by_pool"]) != (EXPECT_T050["n_failing"], EXPECT_T050["by_pool"]):
        sys.exit(f"STOP: layer 1 at t=0.50 gives {a0['n_failing']} failing "
                 f"{a0['by_pool']}, expected {EXPECT_T050['n_failing']} "
                 f"{EXPECT_T050['by_pool']}. The sweep convention does not reduce to the "
                 "active 0.5 rule; do not report it.")
    if abs(l2[0]["pooled_base_rate"] - EXPECT_T050["pooled_base_rate"]) > 1e-12:
        sys.exit(f"STOP: layer 2 at t=0.50 gives pooled {l2[0]['pooled_base_rate']}, "
                 f"expected {EXPECT_T050['pooled_base_rate']}")
    bad = [r["t"] for r in l1 if not r["superset_of_73"]]
    if bad:
        sys.exit(f"STOP: the failing set is NOT a superset of the 73 at t={bad}. "
                 "Nestedness is a precondition of this scan; report and stop.")

    out = {"convention": "sol >= t AND nf >= t AND hem <= 1-t; t=0.50 == the active rule",
           "anchors_verified": {"layer1_t050": [a0["n_failing"], a0["by_pool"]],
                                "layer2_t050_pooled": l2[0]["pooled_base_rate"],
                                "nested_superset_of_73": True},
           "layer1_task_size_300": l1, "layer2_task_difficulty_73": l2,
           "cap": CAP,
           "sources": {"pool300_csv": str(POOL300.relative_to(ROOT)),
                       "pool300_csv_sha256": sha256_file(POOL300),
                       "neighbours_run": str(NEIGH_RUN.relative_to(ROOT)),
                       "neighbours_jsonl_sha256": sha256_file(NEIGH_RUN / "neighbours.jsonl"),
                       "starts_file_sha256": starts_sha,
                       "harness_config_sha256": got},
           "caveats": [
               "Layer 1 is the real task at t. Layer 2 is the SAME 73 peptides under a "
               "higher standard, not the task at t.",
               "Neither layer extrapolates the LLM arm: the loop's acceptance and stopping "
               "consult the 0.5 rule, so a new threshold requires re-running the arm.",
               "random_cap5_* are closed-form WITH replacement; the archived AUDIT 41 "
               "figures used a without-replacement variant (<1 peptide difference there).",
           ]}

    run_dir = Path(a.out) if a.out else unique_run_dir(ROOT / "experiments/runs",
                                                       "threshold_scan_two_layer")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scan.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    budget = Budget()
    budget.start()
    budget.stop()
    ckpt = json.loads((NEIGH_RUN / "manifest.json").read_text(
        encoding="utf-8"))["config"]["checkpoint_sha256"]
    write_manifest(run_dir, exp_id=run_dir.name, seed=a.seed, budget=budget, repo=str(ROOT),
                   config={"task": "two-layer threshold scan (read-only re-judging)",
                           "convention": out["convention"], "thresholds": list(THRESHOLDS),
                           "cap": CAP, "checkpoint_sha256": ckpt, **out["sources"]},
                   model_versions=json.loads((NEIGH_RUN / "manifest.json").read_text(
                       encoding="utf-8"))["model_versions"],
                   extra={"summary": out, "predictor_calls_this_run": 0,
                          "notice": "No predictor call: existing scores re-judged only."})
    print("run dir:", run_dir)
    print("anchors verified:", json.dumps(out["anchors_verified"]))
    print("\nLAYER 1 -- task size, 300 peptides (this is C3)")
    print(f"{'t':>5} {'failing/300':>12} {'hem':>5} {'nf':>4} {'sol':>4} "
          f"{'new vs 0.50':>12} {'new vs prev':>12}")
    for r in l1:
        bp = r["by_pool"]
        print(f"{r['t']:>5.2f} {r['n_failing']:>12} {bp.get('hem',0):>5} {bp.get('nf',0):>4} "
              f"{bp.get('sol',0):>4} {r['n_new_vs_0_50']:>12} {r['n_new_vs_previous_t']:>12}")
    print("\nLAYER 2 -- task difficulty, the SAME 73 peptides (NOT the task at t)")
    print(f"{'t':>5} {'pooled':>8} {'per-start':>10} {'ceiling':>8} {'med f_i':>8} "
          f"{'zero':>5} {'rand cap5 (per-start)':>22} {'rand cap5 (pooled p)':>21}")
    for r in l2:
        print(f"{r['t']:>5.2f} {r['pooled_base_rate']:>8.4f} "
              f"{r['per_start_base_rate_mean']:>10.4f} "
              f"{r['exhaustive_distance1_ceiling']:>8} "
              f"{r['feasible_neighbours_median']:>8.1f} {r['starts_with_zero']:>5} "
              f"{r['random_cap5_expected_per_start_sum']:>22.1f} "
              f"{r['random_cap5_expected_pooled_p']:>21.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
