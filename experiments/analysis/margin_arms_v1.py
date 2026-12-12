"""Phase 1 margin plumbing, arm side (B7, B8): terminal and start margins per
arm, and the side-by-side table input that puts the retired composite S next
to the new margin on the same rows.

    m = min( nf - t_nf , sol - t_sol , t_hem - hem )     reported raw (B0)

Thresholds come from experiments/harness/scoring.py, which reads the config
named by AGENTP_HARNESS_CONFIG; there is no default (CLAUDE.md constraint 2).
S comes from scoring.composite_score, the single source of truth, and is
recomputed from the stored raw scores rather than read from the stored "S"
field, so that the two quantities in the B8 table are computed on the same
rows by the same code path. The stored field is compared against it and any
drift is reported.

This script reads only `results.json` of each run. It loads no model, calls no
LLM, warms no cache and writes nothing into experiments/runs/ or
experiments/feedback_refine/runs/ (B7: cache discipline unchanged).

Usage:
  python margin_arms_v1.py <runs_root> [--json out.json] [--csv out.csv]
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

from experiments.harness import scoring

# The six LLM runs (three seeds per controller) and the ten random-arm seeds.
ARMS = {
    "gpt-6-luna": ["fb_v1_73_s0", "fb_v1_73_s1", "fb_v1_73_s2"],
    "claude-sonnet-5-5": ["fb_claude_v1_73_s0", "fb_claude_v1_73_s1", "fb_claude_v1_73_s2"],
    "random": ["rc_v1_73_s%d" % i for i in range(10)],
}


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
    return {"n": len(v), "mean": sum(v) / len(v), "median": q2,
            "q1": q1, "q3": q3, "iqr": q3 - q1, "min": min(v), "max": max(v)}


def margins(sc):
    """The three signed distances (B5) and their minimum (B0)."""
    d = {
        "m_nf": float(sc["nonfouling"]) - scoring.NF_MIN,
        "m_sol": float(sc["solubility"]) - scoring.SOL_MIN,
        "m_hem": scoring.HEM_MAX - float(sc["hemolysis"]),
    }
    d["m"] = min(d.values())
    return d


def load(runs_root):
    rows = []
    drift = []
    missing = []
    for arm, runs in ARMS.items():
        for run in runs:
            path = os.path.join(runs_root, run, "results.json")
            if not os.path.exists(path):
                missing.append(run)
                continue
            with open(path, "r", encoding="utf-8") as fh:
                doc = json.load(fh)
            for r in doc["rows"]:
                st, fi = r["start_scores"], r["final_scores"]
                sm, fm = margins(st), margins(fi)
                # S recomputed through scoring.composite_score, then checked
                # against the stored field rather than trusted.
                s_start = scoring.composite_score(st["solubility"], st["nonfouling"], st["hemolysis"])
                s_final = scoring.composite_score(fi["solubility"], fi["nonfouling"], fi["hemolysis"])
                for label, stored, recomputed in (("start", st.get("S"), s_start),
                                                  ("final", fi.get("S"), s_final)):
                    if stored is not None and abs(stored - recomputed) > 1e-12:
                        drift.append({"run": run, "seq_id": r["seq_id"], "which": label,
                                      "stored_S": stored, "recomputed_S": recomputed})
                rows.append({
                    "arm": arm, "run": run, "seed": run.rsplit("_s", 1)[-1],
                    "seq_id": r["seq_id"],
                    "start_seq": r["start_seq"], "final_seq": r["final_seq"],
                    "rounds": r.get("rounds"), "n_candidates": r.get("n_candidates"),
                    "stop_reason": r.get("stop_reason"),
                    "final_feasible": bool(r["final_feasible"]),
                    "start_sol": st["solubility"], "start_nf": st["nonfouling"],
                    "start_hem": st["hemolysis"],
                    "final_sol": fi["solubility"], "final_nf": fi["nonfouling"],
                    "final_hem": fi["hemolysis"],
                    "S_start": s_start, "S_final": s_final, "dS": s_final - s_start,
                    "start_m_nf": sm["m_nf"], "start_m_sol": sm["m_sol"],
                    "start_m_hem": sm["m_hem"], "start_m": sm["m"],
                    "m_nf": fm["m_nf"], "m_sol": fm["m_sol"], "m_hem": fm["m_hem"],
                    "m": fm["m"], "dm": fm["m"] - sm["m"],
                })
    return rows, drift, missing


def consistency(rows):
    """final_feasible must agree with m >= 0 and with scoring.is_feasible, the
    same identity B2 checked on the enumerations."""
    bad = []
    for r in rows:
        by_rule = scoring.is_feasible(r["final_sol"], r["final_nf"], r["final_hem"])
        if (r["m"] >= 0) != r["final_feasible"] or by_rule != r["final_feasible"]:
            bad.append(r)
    return bad


def b7(rows):
    out = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            continue
        per_seed = {}
        for run in sorted({r["run"] for r in arm_rows}):
            rr = [r for r in arm_rows if r["run"] == run]
            feas = [r for r in rr if r["final_feasible"]]
            per_seed[run] = {
                "n_peptides": len(rr),
                "n_feasible": len(feas),
                "n_not_feasible": len(rr) - len(feas),
                "terminal_margin_feasible_only": describe([r["m"] for r in feas]),
                "terminal_margin_all": describe([r["m"] for r in rr]),
                "start_margin_all": describe([r["start_m"] for r in rr]),
                "dmargin_all": describe([r["dm"] for r in rr]),
                "dmargin_feasible_only": describe([r["dm"] for r in feas]),
            }
        feas_all = [r for r in arm_rows if r["final_feasible"]]
        out[arm] = {
            "runs": sorted({r["run"] for r in arm_rows}),
            "n_rows": len(arm_rows),
            "n_feasible": len(feas_all),
            "n_not_feasible": len(arm_rows) - len(feas_all),
            "per_seed": per_seed,
            "pooled_terminal_margin_feasible_only": describe([r["m"] for r in feas_all]),
            "pooled_terminal_margin_all": describe([r["m"] for r in arm_rows]),
            "pooled_start_margin": describe([r["start_m"] for r in arm_rows]),
            "pooled_dmargin": describe([r["dm"] for r in arm_rows]),
        }
    return out


def print_b7(res):
    print("\n" + "=" * 100)
    print("B7  PER-ARM TERMINAL MARGINS  (terminal summary restricted to peptides that ended feasible)")
    print("=" * 100)
    for arm, r in res.items():
        print("\n--- %s --- %d rows, %d ended feasible, %d did NOT"
              % (arm, r["n_rows"], r["n_feasible"], r["n_not_feasible"]))
        print("%-22s %5s %5s %6s | %-28s | %-22s | %-22s"
              % ("run", "n", "feas", "notfea", "terminal m (feasible only)",
                 "start m (all)", "dmargin (all)"))
        for run, d in r["per_seed"].items():
            t, s, dm = d["terminal_margin_feasible_only"], d["start_margin_all"], d["dmargin_all"]
            print("%-22s %5d %5d %6d | mean %+.5f med %+.5f | mean %+.5f med %+.5f | mean %+.5f med %+.5f"
                  % (run, d["n_peptides"], d["n_feasible"], d["n_not_feasible"],
                     t.get("mean", float("nan")), t.get("median", float("nan")),
                     s["mean"], s["median"], dm["mean"], dm["median"]))
        t = r["pooled_terminal_margin_feasible_only"]
        print("  pooled terminal m (feasible only): n=%d mean %+.6f median %+.6f IQR %.6f min %+.6f max %+.6f"
              % (t["n"], t["mean"], t["median"], t["iqr"], t["min"], t["max"]))
        print("  pooled start m (all rows):         n=%d mean %+.6f median %+.6f"
              % (r["pooled_start_margin"]["n"], r["pooled_start_margin"]["mean"],
                 r["pooled_start_margin"]["median"]))


def b8(rows):
    """Side-by-side input: retired composite S next to the margin, per arm,
    with the three per-property margins carried alongside (B5)."""
    out = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            continue
        feas = [r for r in arm_rows if r["final_feasible"]]
        out[arm] = {
            "n_rows": len(arm_rows),
            "n_feasible": len(feas),
            "S_terminal": describe([r["S_final"] for r in arm_rows]),
            "S_start": describe([r["S_start"] for r in arm_rows]),
            "dS": describe([r["dS"] for r in arm_rows]),
            "margin_terminal_all": describe([r["m"] for r in arm_rows]),
            "margin_terminal_feasible_only": describe([r["m"] for r in feas]),
            "dmargin": describe([r["dm"] for r in arm_rows]),
            "m_nf_terminal": describe([r["m_nf"] for r in arm_rows]),
            "m_sol_terminal": describe([r["m_sol"] for r in arm_rows]),
            "m_hem_terminal": describe([r["m_hem"] for r in arm_rows]),
        }
    return out


def print_b8(res):
    print("\n" + "=" * 100)
    print("B8  SIDE BY SIDE: RETIRED COMPOSITE S vs NEW MARGIN, SAME ROWS")
    print("=" * 100)
    print("%-20s %6s | %-24s | %-24s | %-36s"
          % ("arm", "n", "retired S (terminal)", "margin m (terminal)", "per-property terminal margins (mean)"))
    for arm, d in res.items():
        print("%-20s %6d | mean %+.5f med %+.5f | mean %+.5f med %+.5f | nf %+.5f  sol %+.5f  hem %+.5f"
              % (arm, d["n_rows"],
                 d["S_terminal"]["mean"], d["S_terminal"]["median"],
                 d["margin_terminal_all"]["mean"], d["margin_terminal_all"]["median"],
                 d["m_nf_terminal"]["mean"], d["m_sol_terminal"]["mean"], d["m_hem_terminal"]["mean"]))
    print("\nchange from start, same rows:")
    print("%-20s | %-22s | %-22s" % ("arm", "dS (retired)", "dmargin (new)"))
    for arm, d in res.items():
        print("%-20s | mean %+.6f med %+.6f | mean %+.6f med %+.6f"
              % (arm, d["dS"]["mean"], d["dS"]["median"],
                 d["dmargin"]["mean"], d["dmargin"]["median"]))


CSV_COLS = ["arm", "run", "seed", "seq_id", "start_seq", "final_seq", "rounds",
            "n_candidates", "stop_reason", "final_feasible",
            "start_sol", "start_nf", "start_hem",
            "final_sol", "final_nf", "final_hem",
            "S_start", "S_final", "dS",
            "start_m_nf", "start_m_sol", "start_m_hem", "start_m",
            "m_nf", "m_sol", "m_hem", "m", "dm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_root")
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    rows, drift, missing = load(args.runs_root)
    print("=" * 100)
    print("B7 / B8  PER-ARM MARGINS")
    print("=" * 100)
    print("thresholds from scoring.py / %s" % os.environ.get("AGENTP_HARNESS_CONFIG"))
    print("  t_nf = %r   t_sol = %r   t_hem = %r"
          % (scoring.NF_MIN, scoring.SOL_MIN, scoring.HEM_MAX))
    print("rows loaded: %d" % len(rows))
    if missing:
        print("MISSING runs: %s" % ", ".join(missing))
    print("stored-vs-recomputed S drift: %d rows%s"
          % (len(drift), "" if not drift else " <- REPORT THESE"))
    for d in drift[:20]:
        print("   %s %s %s stored %.17g recomputed %.17g"
              % (d["run"], d["seq_id"], d["which"], d["stored_S"], d["recomputed_S"]))

    bad = consistency(rows)
    print("rows where final_feasible disagrees with (m >= 0) or is_feasible(): %d of %d"
          % (len(bad), len(rows)))
    for r in bad[:20]:
        print("   %s %s m=%.17g feasible_flag=%s sol=%.17g nf=%.17g hem=%.17g"
              % (r["run"], r["seq_id"], r["m"], r["final_feasible"],
                 r["final_sol"], r["final_nf"], r["final_hem"]))

    r7 = b7(rows)
    print_b7(r7)
    r8 = b8(rows)
    print_b8(r8)

    if args.out_csv:
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLS, lineterminator="\n")
            w.writeheader()
            for r in sorted(rows, key=lambda x: (x["arm"], x["run"], x["seq_id"])):
                w.writerow({k: r[k] for k in CSV_COLS})
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
                "thresholds": {"t_nf": scoring.NF_MIN, "t_sol": scoring.SOL_MIN,
                               "t_hem": scoring.HEM_MAX},
                "arms": {k: v for k, v in ARMS.items()},
                "n_rows": len(rows),
                "missing_runs": missing,
                "stored_vs_recomputed_S_drift": drift,
                "feasibility_disagreements": len(bad),
                "b7_terminal_margins": r7,
                "b8_side_by_side": r8,
            }, fh, indent=2)
        print("wrote %s" % args.out_json)

    return 1 if (bad or drift or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
