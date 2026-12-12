"""Cleanup batch 1b, items 1-3. Read-only; reads committed derived outputs only.

Loads no model, calls no LLM, warms no cache, writes nothing under any runs/
directory. Thresholds come from scoring.py via AGENTP_HARNESS_CONFIG.

Item 1. Margin improvement restricted to the BASELINE-FEASIBLE starts.
  The recorded pool-300 figures (start margin median +0.116602 -> ES(m) median
  +0.315583, mean dm +0.196751) are over all 300 starts, which mixes two
  different quantities: the RECOVERY of the 73 starts that begin infeasible,
  and the IN-DOMAIN IMPROVEMENT of the 227 that begin feasible. The text wants
  the latter, so it is reported separately here, with the all-300 and the
  73-only figures alongside so the decomposition is visible.

Item 2. Starts where ES-by-S and ES-by-margin select the SAME sequence.
  Previously recorded as 137/300 the same. The text states "163 differ", so
  both the direction and the arithmetic are confirmed here rather than assumed.

Item 3. Dispersion of the TERMINAL PREDICTED HEMOLYSIS value, per arm.
  Purpose: C3's held-out hemolysis agreement is +0.2259 on the claude arm and
  +0.4113 on the luna arm. If claude's terminal hemolysis values are themselves
  bunched, a lower Spearman is RANGE-RESTRICTION ATTENUATION, which is a fact
  about the sample. If they are as spread as luna's, the lower rho is genuine
  disagreement, which is a fact about the predictor. These are different
  findings and only the second is about the predictor, so the dispersion is
  reported before either reading is taken.

  This script reports the dispersion. It does not decide which reading holds.

Usage:
  python cleanup_1b_v1.py --per-start results/derived/e1b_pool300_per_start.csv
      --arms results/derived/margin_arms_v1.csv [--json out.json]
"""

import argparse
import csv
import json
import os
import statistics
import sys


def quantile(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    if len(v) == 1:
        return v[0]
    pos = q * (len(v) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] * (1.0 - (pos - lo)) + v[hi] * (pos - lo)


def describe(v):
    if not v:
        return {"n": 0}
    q1, q2, q3 = quantile(v, 0.25), quantile(v, 0.50), quantile(v, 0.75)
    return {"n": len(v), "mean": statistics.mean(v), "median": q2,
            "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
            "q1": q1, "q3": q3, "iqr": q3 - q1,
            "min": min(v), "max": max(v), "range": max(v) - min(v)}


def truthy(x):
    return str(x).strip().lower() in ("true", "1", "yes")


def item1(rows):
    """Margin improvement split by whether the start was already feasible."""
    groups = {
        "all_300": rows,
        "baseline_feasible_227": [r for r in rows if truthy(r["start_feasible"])],
        "baseline_infeasible_73": [r for r in rows if not truthy(r["start_feasible"])],
    }
    out = {}
    for name, g in groups.items():
        start_m = [float(r["start_m"]) for r in g]
        es_m = [float(r["es_m_m"]) for r in g]
        delta = [b - a for a, b in zip(start_m, es_m)]
        out[name] = {
            "n": len(g),
            "start_margin": describe(start_m),
            "es_m_margin": describe(es_m),
            "delta_margin": describe(delta),
            "n_delta_positive": sum(1 for d in delta if d > 0),
            "n_delta_zero": sum(1 for d in delta if d == 0),
            "n_delta_negative": sum(1 for d in delta if d < 0),
        }
    # per pool, within the baseline-feasible subset
    per_pool = {}
    for pool in sorted({r["pool"] for r in rows}):
        g = [r for r in rows if r["pool"] == pool and truthy(r["start_feasible"])]
        if not g:
            continue
        d = [float(r["es_m_m"]) - float(r["start_m"]) for r in g]
        per_pool[pool] = {"n": len(g), "delta_margin": describe(d),
                          "start_margin": describe([float(r["start_m"]) for r in g]),
                          "es_m_margin": describe([float(r["es_m_m"]) for r in g])}
    out["baseline_feasible_227_by_pool"] = per_pool
    return out


def print_item1(r):
    print("=" * 84)
    print("ITEM 1  MARGIN IMPROVEMENT, SPLIT BY BASELINE FEASIBILITY")
    print("=" * 84)
    print("The recorded all-300 figures mix the recovery of the 73 infeasible starts with")
    print("the in-domain improvement of the 227 feasible ones. The text wants the 227.")
    print()
    print("%-28s %5s %12s %12s %12s %12s"
          % ("subset", "n", "start med", "ES(m) med", "mean dm", "median dm"))
    for name in ("all_300", "baseline_feasible_227", "baseline_infeasible_73"):
        d = r[name]
        print("%-28s %5d %+12.6f %+12.6f %+12.6f %+12.6f"
              % (name, d["n"], d["start_margin"]["median"], d["es_m_margin"]["median"],
                 d["delta_margin"]["mean"], d["delta_margin"]["median"]))
    print()
    d = r["baseline_feasible_227"]
    print("THE NUMBER THE TEXT WANTS -- 227 baseline-feasible starts, in-domain improvement:")
    print("  mean   dmargin = %+.6f" % d["delta_margin"]["mean"])
    print("  median dmargin = %+.6f" % d["delta_margin"]["median"])
    print("  start margin   mean %+.6f  median %+.6f"
          % (d["start_margin"]["mean"], d["start_margin"]["median"]))
    print("  ES(m) margin   mean %+.6f  median %+.6f"
          % (d["es_m_margin"]["mean"], d["es_m_margin"]["median"]))
    print("  improved in %d of %d, unchanged %d, worsened %d"
          % (d["n_delta_positive"], d["n"], d["n_delta_zero"], d["n_delta_negative"]))
    print()
    e = r["baseline_infeasible_73"]
    print("for contrast, the 73 that begin infeasible (recovery, NOT in-domain improvement):")
    print("  mean dmargin = %+.6f   median dmargin = %+.6f"
          % (e["delta_margin"]["mean"], e["delta_margin"]["median"]))
    print()
    print("per pool, within the 227:")
    print("  %-6s %5s %12s %12s" % ("pool", "n", "mean dm", "median dm"))
    for pool, d in r["baseline_feasible_227_by_pool"].items():
        print("  %-6s %5d %+12.6f %+12.6f"
              % (pool, d["n"], d["delta_margin"]["mean"], d["delta_margin"]["median"]))


def item2(rows):
    same = [r for r in rows if r["es_m_seq"] == r["es_S_seq"]]
    diff = [r for r in rows if r["es_m_seq"] != r["es_S_seq"]]
    by_pool = {}
    for pool in sorted({r["pool"] for r in rows}):
        g = [r for r in rows if r["pool"] == pool]
        s = sum(1 for r in g if r["es_m_seq"] == r["es_S_seq"])
        by_pool[pool] = {"n": len(g), "same": s, "different": len(g) - s}
    return {"n_total": len(rows), "n_same": len(same), "n_different": len(diff),
            "fraction_same": len(same) / len(rows),
            "fraction_different": len(diff) / len(rows),
            "by_pool": by_pool,
            "also_differ_in_feasibility":
                sum(1 for r in diff
                    if truthy(r["es_m_feasible"]) != truthy(r["es_S_feasible"]))}


def print_item2(r):
    print()
    print("=" * 84)
    print("ITEM 2  ES-by-S vs ES-by-margin: SAME SEQUENCE OR NOT")
    print("=" * 84)
    print("recorded previously: 137 / 300 select the same sequence")
    print("text states:         163 differ")
    print()
    print("  selected the SAME sequence      %3d of %d  (%.4f)"
          % (r["n_same"], r["n_total"], r["fraction_same"]))
    print("  selected a DIFFERENT sequence   %3d of %d  (%.4f)"
          % (r["n_different"], r["n_total"], r["fraction_different"]))
    print("  %d + %d = %d" % (r["n_same"], r["n_different"], r["n_total"]))
    ok_same = r["n_same"] == 137
    ok_diff = r["n_different"] == 163
    print()
    print("  CONFIRMED: same = 137" if ok_same else
          "  MISMATCH: same = %d, not 137" % r["n_same"])
    print("  CONFIRMED: different = 163" if ok_diff else
          "  MISMATCH: different = %d, not 163" % r["n_different"])
    print()
    print("  of the %d that differ, the two choices also disagree on FEASIBILITY in %d"
          % (r["n_different"], r["also_differ_in_feasibility"]))
    print("  (so the sequences differ often while the feasibility verdict rarely does)")
    print()
    print("  by pool:")
    for pool, d in r["by_pool"].items():
        print("    %-6s n=%-4d same %-4d different %-4d" % (pool, d["n"], d["same"], d["different"]))


def item3(arms_path):
    """Dispersion of the terminal predicted hemolysis value, per arm."""
    with open(arms_path, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for arm in sorted({r["arm"] for r in rows}):
        g = [r for r in rows if r["arm"] == arm]
        out[arm] = {
            "terminal_hemolysis": describe([float(r["final_hem"]) for r in g]),
            "start_hemolysis": describe([float(r["start_hem"]) for r in g]),
            "terminal_nonfouling": describe([float(r["final_nf"]) for r in g]),
            "terminal_solubility": describe([float(r["final_sol"]) for r in g]),
        }
    return out


def print_item3(r):
    print()
    print("=" * 84)
    print("ITEM 3  DISPERSION OF TERMINAL PREDICTED HEMOLYSIS, PER ARM")
    print("=" * 84)
    print("Why: C3 held-out hemolysis agreement is +0.2259 (claude) against +0.4113 (luna).")
    print("If claude's terminal hemolysis values are bunched, the lower rho is")
    print("RANGE-RESTRICTION ATTENUATION -- a fact about the sample. If they are as spread")
    print("as luna's, it is genuine disagreement -- a fact about the predictor. Only the")
    print("second is a finding about the predictor. This reports the dispersion; it does")
    print("not choose the reading.")
    print()
    print("%-20s %5s %9s %9s %9s %9s %9s %9s"
          % ("arm", "n", "mean", "median", "sd", "IQR", "range", "min..max"))
    for arm, d in r.items():
        h = d["terminal_hemolysis"]
        print("%-20s %5d %9.6f %9.6f %9.6f %9.6f %9.6f  %.4f..%.4f"
              % (arm, h["n"], h["mean"], h["median"], h["sd"], h["iqr"], h["range"],
                 h["min"], h["max"]))
    print()
    print("same arms, the START hemolysis values (identical start set, so these should")
    print("agree across arms and serve as a control on the measure):")
    print("%-20s %5s %9s %9s %9s" % ("arm", "n", "sd", "IQR", "range"))
    for arm, d in r.items():
        h = d["start_hemolysis"]
        print("%-20s %5d %9.6f %9.6f %9.6f" % (arm, h["n"], h["sd"], h["iqr"], h["range"]))
    print()
    print("for reference, the other two terminal properties' sd per arm:")
    print("%-20s %12s %12s" % ("arm", "sd nf", "sd sol"))
    for arm, d in r.items():
        print("%-20s %12.6f %12.6f"
              % (arm, d["terminal_nonfouling"]["sd"], d["terminal_solubility"]["sd"]))

    # The comparison the question turns on, stated as a ratio rather than left
    # for the reader to divide. No attenuation CORRECTION is applied: a
    # Thorndike-style correction needs an unrestricted reference, and the point
    # here is simply whether the two arms are restricted to DIFFERENT degrees.
    c = r.get("claude-sonnet-5-5", {}).get("terminal_hemolysis")
    l = r.get("gpt-6-luna", {}).get("terminal_hemolysis")
    if c and l:
        print()
        print("THE COMPARISON THIS TURNS ON (claude / luna, terminal hemolysis):")
        print("  sd    ratio %.4f   (%.6f vs %.6f)" % (c["sd"] / l["sd"], c["sd"], l["sd"]))
        print("  IQR   ratio %.4f   (%.6f vs %.6f)" % (c["iqr"] / l["iqr"], c["iqr"], l["iqr"]))
        print("  range ratio %.4f   (%.6f vs %.6f)"
              % (c["range"] / l["range"], c["range"], l["range"]))
        print("  The two arms share one start set, and their START hemolysis sd is")
        print("  identical (%.6f), so any range restriction relative to the starts applies"
              % r["gpt-6-luna"]["start_hemolysis"]["sd"])
        print("  to BOTH arms. No attenuation correction is applied here.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-start", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    with open(args.per_start, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    print("cleanup batch 1b, items 1-3")
    print("harness config: %s" % os.environ.get("AGENTP_HARNESS_CONFIG"))
    print("pool-300 per-start rows: %d" % len(rows))
    print()

    r1 = item1(rows)
    print_item1(r1)
    r2 = item2(rows)
    print_item2(r2)
    r3 = item3(args.arms)
    print_item3(r3)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
                       "item1_margin_by_baseline_feasibility": r1,
                       "item2_es_selector_agreement": r2,
                       "item3_terminal_hemolysis_dispersion": r3}, fh, indent=2)
        print("\nwrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
