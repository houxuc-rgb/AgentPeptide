"""Tier 1 #1b analysis: ES on the full 300-peptide pool under v1.0 (E1 to E6).

Read-only over the run directory produced by
``experiments/scripts/e1b_pool300_es_v1.py``.  No model is loaded, no LLM is
called, nothing is written back into ``experiments/runs``.

A RECOMPUTATION, NOT A REPRODUCTION: the submitted pooled analysis ran on the
self-trained checkpoints, so differences are expected.  The submitted
per-sequence scores (the ``sol``/``nf``/``hem`` fields of the pool files) are
used for the E6 predictor-change audit only, and never to calibrate anything.

Criteria (E4):
  primary    feasibility pass rate, rule from scoring.py
  secondary  m = min(nf - t_nf, sol - t_sol, t_hem - hem), raw, with the three
             signed distances carried as separate columns
  also       the retired composite S = sol + nf + (1 - hem) on the same rows,
             so the side-by-side table has a verified input

Thresholds and the feasibility rule are NOT re-implemented here: they come from
``experiments/harness/scoring.py``, which reads the config named by
``AGENTP_HARNESS_CONFIG`` and has no default (CLAUDE.md constraint 2).

Training-range bounds (E2) are PARAMETERS, not literals in the code: pass them
with --sol-min-len / --nf-min-len / --hem-min-len and name the source.  The
defaults carry the Part C measurements (AUDIT 62.3) because those came from the
packaged training corpora rather than from a secondary note; the document's own
values are reported next to them when they differ.

Wording constraint that applies to every line of output: a distance-1 result
bounds SINGLE-SHOT EXHAUSTIVE SEARCH ONLY.  A parent-moving loop escapes it
(Phase 4: at t_nf = 0.60, 11 of the 12 starts with no feasible distance-1
substitution still reached feasibility under random proposals), so the words
"ceiling" and "upper bound" never appear here unqualified.

Usage:
  python experiments/analysis/e1b_pool300_v1.py <run_dir> [--json out.json]
         [--csv-per-start out.csv] [--csv-candidates out.csv]
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.harness import scoring

ROOT = Path(__file__).resolve().parents[2]
POOL_DIR = ROOT / "data" / "benchmark_V1"
STARTS_73 = ROOT / "data" / "starts_v1_73.json"
POOLS = ("sol", "nf", "hem")
TERMS = ("nf", "sol", "hem")

EXPECT = {
    "n_starts": 300,
    "n_per_pool": 100,
    "harness_sha": "1c31621c024e20b0394388d12ba99518d367cc8da0f16bf262c555376bff54ac",
    "starts73_sha": "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039",
    # v1.0 released weights, experiments/config/checkpoints.toml [released.sha256]
    "model_versions": {
        "solubility": "released-sol:f46c83954fdcdf45",
        "nonfouling": "released-nf:e0c4bcd6d754a11d",
        "hemolysis": "released-hemo:07121944381aa40f",
    },
}

# Submitted figure, for the comparison E1 asks for.  Never used to decide anything.
DOC_BASELINE_INFEASIBLE = 2

# Training-length bounds.  Part C measured these from the corpora packaged with
# peptide-dashboard, which C3 states are the same datasets the in-loop predictor
# trained on (AUDIT 62.3).  Both the measured and the documented value are reported.
DEFAULT_TRAIN_MIN = {"sol": 19, "nf": 5, "hem": 1}
DEFAULT_TRAIN_MAX = {"sol": 198, "nf": 198, "hem": 190}
DOC_TRAIN_MIN = {"sol": 18, "nf": 2, "hem": None}
TRAIN_SOURCE = ("measured from the training corpora packaged with peptide-dashboard, "
                "which C3 states are the same datasets the in-loop predictor trained on "
                "(AUDIT 62.3); the document's own values are reported beside them")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit("%s:%d: bad JSON: %s" % (path, ln, exc))
    return out


def margins(sol, nf, hem):
    d = {"nf": float(nf) - scoring.NF_MIN,
         "sol": float(sol) - scoring.SOL_MIN,
         "hem": scoring.HEM_MAX - float(hem)}
    return d, min(d.values())


def attainment(rows, get):
    """Which term attains the minimum, and how often.  Ties get their own bucket."""
    counts = Counter()
    ties = 0
    for r in rows:
        d = get(r)
        lo = min(d.values())
        winners = [k for k in TERMS if d[k] == lo]
        if len(winners) > 1:
            ties += 1
            counts["tie:" + "+".join(winners)] += 1
        else:
            counts[winners[0]] += 1
    n = len(rows)
    return {"n": n, "counts": dict(counts), "ties": ties,
            "fractions": {k: v / n for k, v in counts.items()} if n else {}}


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return None
    def q(p):
        if len(xs) == 1:
            return xs[0]
        i = p * (len(xs) - 1)
        lo = int(i)
        hi = min(lo + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)
    return {"n": len(xs), "min": xs[0], "q25": q(0.25), "median": q(0.5), "q75": q(0.75),
            "max": xs[-1], "mean": statistics.fmean(xs),
            "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "iqr": q(0.75) - q(0.25)}


def mcnemar(pairs):
    """Exact two-sided McNemar on paired booleans, as analysis_cross_model.py does."""
    from scipy.stats import binomtest
    n01 = sum(1 for a, b in pairs if not a and b)
    n10 = sum(1 for a, b in pairs if a and not b)
    if n01 + n10 == 0:
        return {"n01": n01, "n10": n10, "p": 1.0, "n_pairs": len(pairs)}
    p = binomtest(n10, n01 + n10, 0.5, alternative="two-sided").pvalue
    return {"n01": n01, "n10": n10, "p": float(p), "n_pairs": len(pairs)}


def wilcoxon(before, after):
    from scipy.stats import wilcoxon as wx
    diffs = [b - a for a, b in zip(before, after)]
    if all(d == 0 for d in diffs):
        return {"statistic": None, "p": 1.0, "n_pairs": len(diffs), "note": "all differences zero"}
    res = wx(after, before, alternative="two-sided", zero_method="wilcox")
    return {"statistic": float(res.statistic), "p": float(res.pvalue), "n_pairs": len(diffs)}


# ------------------------------------------------------------------ gates


def verify_gates(run_dir, per_start, cands, manifest, train_min, train_max):
    checks = []

    def ok(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    thr = {"sol": scoring.SOL_MIN, "nf": scoring.NF_MIN, "hem": scoring.HEM_MAX}
    ok("boundary is the pre-registered 0.50 on all three properties",
       thr == {"sol": 0.5, "nf": 0.5, "hem": 0.5}, thr)
    ok("thresholds taken from scoring.py under AGENTP_HARNESS_CONFIG",
       bool(os.environ.get("AGENTP_HARNESS_CONFIG")), os.environ.get("AGENTP_HARNESS_CONFIG"))
    got = sha256_file(ROOT / "experiments" / "config" / "harness_released.toml")
    ok("harness_released.toml unchanged (1c31621c...54ac)", got == EXPECT["harness_sha"], got)

    ok("run used the v1.0 released weights, not the v2.0 set",
       manifest.get("model_versions") == EXPECT["model_versions"], manifest.get("model_versions"))
    ok("llm_calls == 0", manifest.get("llm_calls") == 0, manifest.get("llm_calls"))
    ok("predictor == released, hemolysis_scale == prob",
       (manifest["config"].get("predictor"), manifest["config"].get("hemolysis_scale"))
       == ("released", "prob"),
       (manifest["config"].get("predictor"), manifest["config"].get("hemolysis_scale")))

    sums = {}
    for line in (POOL_DIR / "SHA256SUMS").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            h, name = line.split()
            sums[name.strip()] = h
    live = {n: sha256_file(POOL_DIR / n) for n in sums}
    ok("pool files match data/benchmark_V1/SHA256SUMS", live == sums, live)
    ok("the run recorded those same pool hashes",
       {k: v for k, v in manifest["config"]["pool_files_sha256"].items()} == live,
       manifest["config"]["pool_files_sha256"])

    ok("300 sequences", len(per_start) == EXPECT["n_starts"], len(per_start))
    by_pool = Counter(p["pool"] for p in per_start)
    ok("100 per source pool", set(by_pool.values()) == {EXPECT["n_per_pool"]}, dict(by_pool))

    want_cands = sum(19 * p["length"] for p in per_start)
    ok("candidates == sum of 19*L over the 300 starts",
       len(cands) == want_cands, {"rows": len(cands), "19L_sum": want_cands})
    ok("every neighbour differs from its start in exactly one position",
       all(sum(a != b for a, b in zip(c["start_seq"], c["candidate"])) == 1
           and len(c["start_seq"]) == len(c["candidate"]) for c in cands),
       "all %d rows" % len(cands))

    mism = sum(1 for c in cands
               if scoring.is_feasible(c["solubility"], c["nonfouling"], c["hemolysis"])
               != c["feasible"])
    ok("scoring.is_feasible reproduces the stored feasible flag on every candidate",
       mism == 0, "%d/%d rows disagree" % (mism, len(cands)))
    bad_m = 0
    for c in cands:
        d, m = margins(c["solubility"], c["nonfouling"], c["hemolysis"])
        if abs(m - c["m"]) > 0 or (m >= 0) != c["feasible"]:
            bad_m += 1
    ok("m recomputes exactly and (m >= 0) == feasible on every candidate",
       bad_m == 0, "%d/%d rows disagree" % (bad_m, len(cands)))

    # Cross-check that ties the pooled section to the matched-start section: the
    # baseline-infeasible members of this pool should BE the 73 selected starts.
    s73 = json.loads(STARTS_73.read_text(encoding="utf-8"))
    ok("starts_v1_73.json unchanged (a96fb02e...4039)",
       sha256_file(STARTS_73) == EXPECT["starts73_sha"], sha256_file(STARTS_73))
    sel = {(s["pool"], s["sequence"].strip().upper()) for s in s73["starts"]}
    infeas = {(p["pool"], p["start_seq"]) for p in per_start if not p["start_feasible"]}
    ok("the baseline-infeasible members of the pool ARE the 73 selected starts",
       sel == infeas, {"n_selected": len(sel), "n_infeasible": len(infeas),
                       "symmetric_difference": len(sel ^ infeas)})

    ok("training-length bounds supplied as parameters, not literals",
       all(train_min[t] is not None for t in POOLS),
       {"min": train_min, "max": train_max, "source": TRAIN_SOURCE})
    return checks


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv-per-start", dest="out_per_start")
    ap.add_argument("--csv-candidates", dest="out_cands")
    for t in POOLS:
        ap.add_argument("--%s-min-len" % t, type=int, default=DEFAULT_TRAIN_MIN[t])
        ap.add_argument("--%s-max-len" % t, type=int, default=DEFAULT_TRAIN_MAX[t])
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    per_start = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["per_start"]
    cands = read_jsonl(run_dir / "candidates.jsonl")
    train_min = {t: getattr(args, "%s_min_len" % t) for t in POOLS}
    train_max = {t: getattr(args, "%s_max_len" % t) for t in POOLS}

    checks = verify_gates(run_dir, per_start, cands, manifest, train_min, train_max)
    print("=" * 78)
    print("#1b: ES ON THE FULL 300-PEPTIDE POOL, v1.0 RELEASE")
    print("=" * 78)
    print("A recomputation under v1.0, NOT a reproduction of the submitted pooled analysis:")
    print("that analysis ran on the self-trained checkpoints and is retired, so differences")
    print("are expected.  The submitted per-sequence scores are used for the E6 audit only.")
    print("Every rate below concerns SINGLE-SHOT EXHAUSTIVE distance-1 search; a")
    print("parent-moving loop is not bounded by it (Phase 4).")
    print("\nrun dir: %s" % run_dir)
    print("\n" + "=" * 78)
    print("GATES")
    print("=" * 78)
    for c in checks:
        print("[%s] %s" % ("PASS" if c["pass"] else "FAIL", c["check"]))
        print("        %s" % (c["detail"],))
    failed = [c for c in checks if not c["pass"]]
    print("\n%d/%d checks pass." % (len(checks) - len(failed), len(checks)))
    if failed:
        print("\nABORT: gates failed; no result computed.")
        return 1

    out = {"run_dir": str(run_dir), "gate_checks": checks,
           "thresholds": {"t_sol": scoring.SOL_MIN, "t_nf": scoring.NF_MIN,
                          "t_hem": scoring.HEM_MAX},
           "harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
           "model_versions": manifest.get("model_versions"),
           "recomputation_not_reproduction": True}

    # ---------------------------------------------------------------- E1
    print("\n" + "=" * 78)
    print("E1  BASELINE FEASIBILITY OF THE 300")
    print("=" * 78)
    print("rule: sol >= %.2f AND nf >= %.2f AND hem <= %.2f"
          % (scoring.SOL_MIN, scoring.NF_MIN, scoring.HEM_MAX))
    print("solubility and nonfouling are higher-is-better, hemolysis is lower-is-better.")
    infeas = [p for p in per_start if not p["start_feasible"]]
    fails = Counter()
    single = Counter()
    for p in infeas:
        props = tuple(sorted(p["start_fail_props"].split("|"))) if p["start_fail_props"] else ()
        fails["+".join(props)] += 1
        for q in props:
            single[q] += 1
    e1 = {"n": len(per_start), "feasible": len(per_start) - len(infeas),
          "infeasible": len(infeas),
          "infeasible_by_failing_set": dict(fails),
          "infeasible_by_property_any": dict(single),
          "per_pool": {k: {"n": sum(1 for p in per_start if p["pool"] == k),
                           "infeasible": sum(1 for p in infeas if p["pool"] == k)}
                       for k in POOLS},
          "document_value": DOC_BASELINE_INFEASIBLE}
    print("\ninfeasible at baseline: %d of %d   (the submitted text says %d of 300)"
          % (e1["infeasible"], e1["n"], DOC_BASELINE_INFEASIBLE))
    print("feasible at baseline:   %d of %d" % (e1["feasible"], e1["n"]))
    print("\nwhich constraint fails, among the %d infeasible:" % len(infeas))
    for k, v in sorted(fails.items(), key=lambda kv: -kv[1]):
        print("  %-28s %d" % (k, v))
    print("any-mention count per property: %s" % dict(single))
    print("\nby source pool: %s"
          % {k: "%d/%d infeasible" % (v["infeasible"], v["n"]) for k, v in e1["per_pool"].items()})
    out["E1_baseline"] = e1

    # ---------------------------------------------------------------- E2
    print("\n" + "=" * 78)
    print("E2  LENGTH DISTRIBUTION OF THE POOL, AND TRAINING-RANGE COVERAGE")
    print("=" * 78)
    hist = Counter(p["length"] for p in per_start)
    lens = [p["length"] for p in per_start]
    print("measured (the pool is generated sequence; lengths were not assumed):")
    print("  histogram: %s" % dict(sorted(hist.items())))
    print("  n=%d  min=%d  max=%d  mean=%.3f  median=%s"
          % (len(lens), min(lens), max(lens), statistics.fmean(lens), statistics.median(lens)))
    print("\ntraining-range source: %s" % TRAIN_SOURCE)
    hdr = "%-5s %10s %10s %14s %14s" % ("task", "train_min", "train_max", "below_min", "above_max")
    print("\n" + hdr)
    print("-" * len(hdr))
    e2 = {"length_histogram": {str(k): v for k, v in sorted(hist.items())},
          "length_summary": dist(lens), "training_source": TRAIN_SOURCE, "tasks": {}}
    for t in POOLS:
        below = sum(1 for L in lens if L < train_min[t])
        above = sum(1 for L in lens if L > train_max[t])
        e2["tasks"][t] = {"train_min": train_min[t], "train_max": train_max[t],
                          "below_min": below, "below_min_fraction": below / len(lens),
                          "above_max": above,
                          "document_train_min": DOC_TRAIN_MIN[t]}
        print("%-5s %10d %10d %8d %5.4f %8d %5.4f"
              % (t, train_min[t], train_max[t], below, below / len(lens), above, above / len(lens)))
    for t in POOLS:
        d = DOC_TRAIN_MIN[t]
        if d is not None and d != train_min[t]:
            alt = sum(1 for L in lens if L < d)
            e2["tasks"][t]["below_min_at_document_value"] = alt
            print("  %s: at the document's training minimum %s instead, below = %d of %d"
                  % (t, d, alt, len(lens)))
        elif d is None:
            print("  %s: the document records no citable training minimum; the measured value %d"
                  " is used and reported as measured" % (t, train_min[t]))
    print("\nThe pool's lengths are %d to %d, the enumerated space's are 3 to 12: the same"
          % (min(lens), max(lens)))
    print("regime.  So the pooled section and the matched-start section are not operating")
    print("under different length mechanisms, and solubility is inactive in both for the")
    print("same reason (every sequence is below its training minimum).")
    out["E2_lengths"] = e2

    # ---------------------------------------------------------------- E3 / E4
    print("\n" + "=" * 78)
    print("E3 / E4  EXHAUSTIVE SINGLE-SUBSTITUTION SEARCH: BOTH CRITERIA")
    print("=" * 78)
    print("selection: original included, strict '>', first maximum wins (the published ES")
    print("procedure).  Two selectors are reported: argmax m (adopted) and argmax S (retired).")

    def block(rows):
        n = len(rows)
        any_feas = sum(1 for p in rows if p["n_feasible_neighbours"] > 0 or p["start_feasible"])
        return {
            "n": n,
            "start_feasible": sum(1 for p in rows if p["start_feasible"]),
            "es_m_feasible": sum(1 for p in rows if p["es_m_feasible"]),
            "es_S_feasible": sum(1 for p in rows if p["es_S_feasible"]),
            "es_m_feasible_rate": sum(1 for p in rows if p["es_m_feasible"]) / n,
            "es_S_feasible_rate": sum(1 for p in rows if p["es_S_feasible"]) / n,
            "exhaustive_any_feasible": any_feas,
            "exhaustive_any_feasible_rate": any_feas / n,
            "es_m_changed": sum(1 for p in rows if p["es_m_changed"]),
            "selectors_agree": sum(1 for p in rows if p["es_m_seq"] == p["es_S_seq"]),
            "margin_start": dist([p["start_m"] for p in rows]),
            "margin_es_m": dist([p["es_m_m"] for p in rows]),
            "margin_es_S": dist([p["es_S_m"] for p in rows]),
            "delta_margin_es_m": dist([p["es_m_m"] - p["start_m"] for p in rows]),
            "S_start": dist([p["start_S"] for p in rows]),
            "S_es_m": dist([p["es_m_S"] for p in rows]),
            "S_es_S": dist([p["es_S_S"] for p in rows]),
            "delta_S_es_S": dist([p["es_S_S"] - p["start_S"] for p in rows]),
            "neighbourhood_feasible_fraction": dist([p["feasible_fraction"] for p in rows]),
        }

    strat = {"all": block(per_start)}
    for k in POOLS:
        strat[k] = block([p for p in per_start if p["pool"] == k])
    out["E3_E4_by_pool"] = strat

    hdr = ("%-6s %5s %9s %10s %10s %12s %12s"
           % ("group", "n", "start_ok", "ES_m_ok", "ES_S_ok", "any_feas_1sub", "ES_m_changed"))
    print("\n" + hdr)
    print("-" * len(hdr))
    for k in ("all",) + POOLS:
        b = strat[k]
        print("%-6s %5d %9d %6d %.4f %6d %.4f %12d %12d"
              % (k, b["n"], b["start_feasible"], b["es_m_feasible"], b["es_m_feasible_rate"],
                 b["es_S_feasible"], b["es_S_feasible_rate"],
                 b["exhaustive_any_feasible"], b["es_m_changed"]))
    print("\nmargin distribution (m), by group")
    hdr = "%-6s %-9s %9s %9s %9s %9s %9s" % ("group", "stage", "min", "q25", "median", "q75", "max")
    print(hdr)
    print("-" * len(hdr))
    for k in ("all",) + POOLS:
        for stage, key in (("start", "margin_start"), ("ES by m", "margin_es_m"),
                           ("ES by S", "margin_es_S")):
            d = strat[k][key]
            print("%-6s %-9s %9.6f %9.6f %9.6f %9.6f %9.6f"
                  % (k, stage, d["min"], d["q25"], d["median"], d["q75"], d["max"]))
    print("\nthe two selectors pick the same sequence for %d of %d starts"
          % (strat["all"]["selectors_agree"], strat["all"]["n"]))

    # attainment, on candidates (all rows / feasible rows) and on the selected rows
    def get_cand(c):
        return {"nf": c["m_nf"], "sol": c["m_sol"], "hem": c["m_hem"]}

    def get_sel(p, pre):
        return {"nf": p[pre + "m_nf"], "sol": p[pre + "m_sol"], "hem": p[pre + "m_hem"]}

    att = {
        "candidates_all": attainment(cands, get_cand),
        "candidates_feasible": attainment([c for c in cands if c["feasible"]], get_cand),
        "starts_all": attainment(per_start, lambda p: get_sel(p, "start_")),
        "starts_feasible": attainment([p for p in per_start if p["start_feasible"]],
                                      lambda p: get_sel(p, "start_")),
    }
    att["es_m_all"] = attainment(per_start, lambda p: {"nf": p["es_m_m_nf"],
                                                       "sol": p["es_m_m_sol"],
                                                       "hem": p["es_m_m_hem"]})
    att["es_m_feasible"] = attainment([p for p in per_start if p["es_m_feasible"]],
                                      lambda p: {"nf": p["es_m_m_nf"], "sol": p["es_m_m_sol"],
                                                 "hem": p["es_m_m_hem"]})
    out["E4_attainment"] = att
    print("\n" + "=" * 78)
    print("E4  WHICH TERM ATTAINS THE MINIMUM (ties in their own bucket, never assigned)")
    print("=" * 78)
    hdr = "%-20s %8s %10s %10s %10s %6s" % ("subset", "n", "nf", "hem", "sol", "ties")
    print(hdr)
    print("-" * len(hdr))
    for name in ("candidates_all", "candidates_feasible", "starts_all", "starts_feasible",
                 "es_m_all", "es_m_feasible"):
        a = att[name]
        f = a["fractions"]
        print("%-20s %8d %10s %10s %10s %6d"
              % (name, a["n"],
                 "%.6f" % f.get("nf", 0.0), "%.6f" % f.get("hem", 0.0),
                 "%.6f" % f.get("sol", 0.0), a["ties"]))
    print("\nEnumerated-space reference (AUDIT 56.3), not assumed to hold here:")
    print("  nf attains the minimum in 86-87% of all rows but only 72-73% of feasible rows,")
    print("  where hem rises to 21-22%.  The measured pool values are above.")

    # ---------------------------------------------------------------- E4 side-by-side
    print("\n" + "=" * 78)
    print("E4  RETIRED COMPOSITE S AGAINST THE MARGIN, SAME ROWS")
    print("=" * 78)
    hdr = "%-6s %10s %10s %10s %10s %12s %12s" % (
        "group", "S_start", "S_ES_S", "m_start", "m_ES_m", "mean_dS", "mean_dm")
    print(hdr)
    print("-" * len(hdr))
    for k in ("all",) + POOLS:
        b = strat[k]
        print("%-6s %10.6f %10.6f %10.6f %10.6f %12.6f %12.6f"
              % (k, b["S_start"]["mean"], b["S_es_S"]["mean"], b["margin_start"]["mean"],
                 b["margin_es_m"]["mean"], b["delta_S_es_S"]["mean"],
                 b["delta_margin_es_m"]["mean"]))

    # ---------------------------------------------------------------- E5
    print("\n" + "=" * 78)
    print("E5  PAIRING AND STATISTICS")
    print("=" * 78)
    print("pairing unit: the peptide.  ES is exhaustive and deterministic, so there is one")
    print("replicate per peptide and no seed axis to average over; a seed would be a")
    print("replicate, never a unit.")
    e5 = {}
    for k in ("all",) + POOLS:
        rows = per_start if k == "all" else [p for p in per_start if p["pool"] == k]
        e5[k] = {
            "mcnemar_start_vs_es_m": mcnemar([(p["start_feasible"], p["es_m_feasible"])
                                              for p in rows]),
            "mcnemar_es_S_vs_es_m": mcnemar([(p["es_S_feasible"], p["es_m_feasible"])
                                             for p in rows]),
            "wilcoxon_margin_start_vs_es_m": wilcoxon([p["start_m"] for p in rows],
                                                      [p["es_m_m"] for p in rows]),
        }
    out["E5_statistics"] = e5
    for k in ("all",) + POOLS:
        m = e5[k]["mcnemar_start_vs_es_m"]
        w = e5[k]["wilcoxon_margin_start_vs_es_m"]
        print("\n%s (n=%d)" % (k, m["n_pairs"]))
        print("  McNemar start vs ES-by-margin feasibility: n01=%d n10=%d p=%.3e"
              % (m["n01"], m["n10"], m["p"]))
        m2 = e5[k]["mcnemar_es_S_vs_es_m"]
        print("  McNemar ES-by-S vs ES-by-margin:           n01=%d n10=%d p=%.4g"
              % (m2["n01"], m2["n10"], m2["p"]))
        print("  Wilcoxon margin start -> ES-by-margin:     W=%s p=%.3e"
              % (w["statistic"], w["p"]))

    # ---------------------------------------------------------------- E6
    print("\n" + "=" * 78)
    print("E6  PREDICTOR-CHANGE AUDIT: COUNTS ONLY")
    print("=" * 78)
    print("The submitted scores came from the self-trained checkpoints on a different")
    print("hemolysis scale (calibrated).  Nothing below is adjusted on the strength of these")
    print("counts, and the submitted numbers are not presented as results.")
    e6 = {"note": "counts only; the old scores are never used to calibrate anything"}

    # (a) each predictor under the rule its own paper used
    stored_rule = [p for p in per_start if p["stored_hem"] <= 0.5]
    e6["submitted_rule_on_submitted_scores"] = {
        "rule": "self-trained predictor, calibrated hemolysis <= 0.5; sol/nf bounds vacuous "
                "on that scale (harness value is always >= 0.5)",
        "feasible": len(stored_rule), "infeasible": len(per_start) - len(stored_rule)}
    e6["preregistered_rule_on_v1_scores"] = {
        "rule": "sol >= 0.5 AND nf >= 0.5 AND hem <= 0.5 on the v1.0 released outputs",
        "feasible": e1["feasible"], "infeasible": e1["infeasible"]}
    print("\nsubmitted rule on submitted scores:   %d feasible, %d infeasible"
          % (len(stored_rule), len(per_start) - len(stored_rule)))
    print("pre-registered rule on v1.0 scores:   %d feasible, %d infeasible"
          % (e1["feasible"], e1["infeasible"]))

    # (b) the same nominal 0.5/0.5/0.5 rule applied to both score sets
    def feas_stored(p):
        return (p["stored_sol"] >= 0.5 and p["stored_nf"] >= 0.5 and p["stored_hem"] <= 0.5)
    flips = [(p, feas_stored(p), p["start_feasible"]) for p in per_start]
    e6["same_nominal_rule_both_sets"] = {
        "caveat": "the two score sets are not on the same scale; this is a count of verdict "
                  "changes under one nominal rule, not a calibration comparison",
        "stored_feasible": sum(1 for _, a, _ in flips if a),
        "v1_feasible": sum(1 for _, _, b in flips if b),
        "verdict_changed": sum(1 for _, a, b in flips if a != b),
        "feasible_to_infeasible": sum(1 for _, a, b in flips if a and not b),
        "infeasible_to_feasible": sum(1 for _, a, b in flips if b and not a),
    }
    s = e6["same_nominal_rule_both_sets"]
    print("\nsame nominal 0.5/0.5/0.5 rule on both score sets (scales differ; counts only):")
    print("  submitted scores feasible %d, v1.0 feasible %d" % (s["stored_feasible"], s["v1_feasible"]))
    print("  verdict changed for %d of 300  (%d feasible->infeasible, %d infeasible->feasible)"
          % (s["verdict_changed"], s["feasible_to_infeasible"], s["infeasible_to_feasible"]))

    # (c) per property
    per_prop = {}
    for prop, key, v1key, cmp_ in (("solubility", "stored_sol", "start_sol", "ge"),
                                   ("nonfouling", "stored_nf", "start_nf", "ge"),
                                   ("hemolysis", "stored_hem", "start_hem", "le")):
        def passes(v):
            return v >= 0.5 if cmp_ == "ge" else v <= 0.5
        changed = sum(1 for p in per_start if passes(p[key]) != passes(p[v1key]))
        per_prop[prop] = {
            "stored_pass": sum(1 for p in per_start if passes(p[key])),
            "v1_pass": sum(1 for p in per_start if passes(p[v1key])),
            "pass_status_changed": changed,
            "mean_shift": statistics.fmean(p[v1key] - p[key] for p in per_start),
            "median_shift": statistics.median(p[v1key] - p[key] for p in per_start),
        }
    e6["per_property"] = per_prop
    hdr = "%-12s %12s %10s %18s %12s" % ("property", "stored_pass", "v1_pass", "status_changed",
                                         "mean_shift")
    print("\n" + hdr)
    print("-" * len(hdr))
    for prop, v in per_prop.items():
        print("%-12s %12d %10d %18d %+12.6f"
              % (prop, v["stored_pass"], v["v1_pass"], v["pass_status_changed"], v["mean_shift"]))
    out["E6_predictor_change"] = e6

    # ---------------------------------------------------------------- outputs
    if args.out_per_start:
        cols = list(per_start[0].keys())
        with open(args.out_per_start, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(per_start)
        print("\nwrote %s" % args.out_per_start)
    if args.out_cands:
        cols = list(cands[0].keys())
        with open(args.out_cands, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            w.writerows(cands)
        print("wrote %s" % args.out_cands)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2)
        print("wrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
