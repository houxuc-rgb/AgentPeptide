"""Phase 1 margin plumbing (B0-B9): the raw multi-property margin

    m = min( nf - t_nf , sol - t_sol , t_hem - hem )

on the two enumerated spaces, reported raw (no standardization, no
per-property rescaling).  Larger m is better among feasible solutions.

Thresholds come from experiments/harness/scoring.py, which reads the harness
config named by AGENTP_HARNESS_CONFIG.  They are NOT hard-coded here, and
there is deliberately no default config (CLAUDE.md constraint 2).

Spaces (B1 structural warning):
  SUB  substitution-only        = <neigh_run>/neighbours.jsonl   (8,683 rows)
  VAR  variable-length union    = SUB + <agg_run>/edits.jsonl    (19,236 rows)
  edits.jsonl holds insertions + deletions ONLY; the aggressive run reuses the
  substitutions by reference (`substitutions_reused_run`) rather than
  restating them.  Treating edits.jsonl as the whole space silently drops
  8,683 candidates.  Built as a union here, as in sweep_thresholds_c3.py.

Usage:
  python -I margin_v1.py <neigh_run_dir> <agg_run_dir> [--gate-only] [--json out.json]
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

from experiments.harness import scoring

# The three signed distances, in the order the B0 definition writes them.
TERMS = ("nf", "sol", "hem")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit("%s:%d: bad JSON: %s" % (path, ln, exc))
    return rows


def margins(sol, nf, hem):
    """The three per-property signed distances (B5) and their minimum (B0)."""
    d = {
        "nf": float(nf) - scoring.NF_MIN,
        "sol": float(sol) - scoring.SOL_MIN,
        "hem": scoring.HEM_MAX - float(hem),
    }
    return d, min(d.values())


def load_space(neigh_dir, agg_dir):
    """Return (sub_rows, indel_rows) as flat lists of normalized dicts."""
    out = []
    for tag, path in (
        ("sub", os.path.join(neigh_dir, "neighbours.jsonl")),
        ("indel", os.path.join(agg_dir, "edits.jsonl")),
    ):
        rows = []
        for r in read_jsonl(path):
            d, m = margins(r["solubility"], r["nonfouling"], r["hemolysis"])
            rows.append(
                {
                    "space": tag,
                    "seq_id": r["seq_id"],
                    "pool": r.get("pool"),
                    "start_seq": r.get("start_seq"),
                    "candidate": r.get("neighbour") or r.get("candidate"),
                    "edit_type": r.get("edit_type", "substitution"),
                    "to": r.get("to"),
                    "from": r.get("from"),
                    "position": r.get("position"),
                    "sol": float(r["solubility"]),
                    "nf": float(r["nonfouling"]),
                    "hem": float(r["hemolysis"]),
                    "S": r.get("S"),
                    "stored_feasible": bool(r["feasible"]),
                    "m_nf": d["nf"],
                    "m_sol": d["sol"],
                    "m_hem": d["hem"],
                    "m": m,
                }
            )
        out.append(rows)
    return out[0], out[1]


def gate(rows):
    """B2.  (m >= 0) != stored_feasible must hold for 0 of 19,236 rows.

    Also cross-checks the sign test against scoring.is_feasible, the single
    source of truth for the feasibility rule, so that a disagreement tells us
    which of the two identities broke.
    """
    bad_sign = []
    bad_rule = []
    for i, r in enumerate(rows):
        by_rule = scoring.is_feasible(r["sol"], r["nf"], r["hem"])
        if (r["m"] >= 0) != r["stored_feasible"]:
            bad_sign.append((i, r))
        if by_rule != r["stored_feasible"]:
            bad_rule.append((i, r))
    return bad_sign, bad_rule


def report_gate(rows, bad_sign, bad_rule):
    n = len(rows)
    print("=" * 78)
    print("B2 GATE CHECK")
    print("=" * 78)
    print("thresholds from scoring.py / %s" % os.environ.get("AGENTP_HARNESS_CONFIG"))
    print("  t_nf = %r   t_sol = %r   t_hem = %r" % (scoring.NF_MIN, scoring.SOL_MIN, scoring.HEM_MAX))
    print("  m = min( nf - t_nf , sol - t_sol , t_hem - hem ), reported raw")
    print()
    print("rows: %d substitution + %d insertion/deletion = %d"
          % (sum(1 for r in rows if r["space"] == "sub"),
             sum(1 for r in rows if r["space"] == "indel"),
             n))
    print("stored feasible: %d" % sum(1 for r in rows if r["stored_feasible"]))
    print("m >= 0:          %d" % sum(1 for r in rows if r["m"] >= 0))
    print()
    print("count of rows where (m >= 0) != stored_feasible   %d of %d" % (len(bad_sign), n))
    print("count of rows where is_feasible() != stored_feasible   %d of %d" % (len(bad_rule), n))

    if bad_sign or bad_rule:
        print("\nFAIL: the margin sign test is not an identity on these rows.")
        seen = set()
        for label, bad in (("sign-test", bad_sign), ("scoring-rule", bad_rule)):
            for i, r in bad[:50]:
                k = (label, i)
                if k in seen:
                    continue
                seen.add(k)
                print(
                    "  [%s] row %d %s %s/%s %s  sol=%.17g nf=%.17g hem=%.17g"
                    "  m_sol=%.17g m_nf=%.17g m_hem=%.17g m=%.17g  stored=%s"
                    % (label, i, r["space"], r["seq_id"], r["edit_type"], r["candidate"],
                       r["sol"], r["nf"], r["hem"],
                       r["m_sol"], r["m_nf"], r["m_hem"], r["m"], r["stored_feasible"])
                )
            if len(bad) > 50:
                print("  ... %d more %s rows" % (len(bad) - 50, label))
        return False

    print("\nPASS: (m >= 0) == stored_feasible on all %d rows, and the sign test"
          "\n      agrees with scoring.is_feasible() on all %d rows." % (n, n))
    return True


def boundary_census(rows):
    """How many rows sit exactly on a boundary, i.e. where the inclusive/strict
    distinction and the >= 0 vs > 0 distinction could have differed."""
    c = defaultdict(int)
    for r in rows:
        if r["m_sol"] == 0.0:
            c["sol == t_sol"] += 1
        if r["m_nf"] == 0.0:
            c["nf == t_nf"] += 1
        if r["m_hem"] == 0.0:
            c["hem == t_hem"] += 1
        if r["m"] == 0.0:
            c["m == 0 exactly"] += 1
    return dict(c)


# ---------------------------------------------------------------- B3 distributions


def quantile(sorted_vals, q):
    """Linear-interpolation quantile (numpy's default 'linear' method), so the
    IQR here matches what numpy.percentile would give."""
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def describe(vals):
    v = sorted(vals)
    if not v:
        return {"n": 0}
    q1, q2, q3 = quantile(v, 0.25), quantile(v, 0.50), quantile(v, 0.75)
    return {
        "n": len(v),
        "median": q2,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": v[0],
        "max": v[-1],
        "mean": sum(v) / len(v),
    }


def b3(spaces):
    """Margin distributions, all rows and feasible rows, plus the per-start
    mean/median and the distribution of those across the 73 starts."""
    out = {}
    for name, rows in spaces.items():
        per_start_mean = []
        per_start_median = []
        by_start = defaultdict(list)
        for r in rows:
            by_start[r["seq_id"]].append(r["m"])
        for key in sorted(by_start):
            v = sorted(by_start[key])
            per_start_mean.append(sum(v) / len(v))
            per_start_median.append(quantile(v, 0.50))
        out[name] = {
            "all_rows": describe([r["m"] for r in rows]),
            "feasible_rows": describe([r["m"] for r in rows if r["stored_feasible"]]),
            "n_starts": len(by_start),
            "across_starts_of_per_start_mean": describe(per_start_mean),
            "across_starts_of_per_start_median": describe(per_start_median),
            "per_start": {
                key: {
                    "n": len(by_start[key]),
                    "mean": sum(by_start[key]) / len(by_start[key]),
                    "median": quantile(sorted(by_start[key]), 0.50),
                }
                for key in sorted(by_start)
            },
        }
    return out


def print_b3(res):
    print("\n" + "=" * 78)
    print("B3  MARGIN DISTRIBUTIONS")
    print("=" * 78)
    for name, r in res.items():
        print("\n--- %s space (n=%d rows, %d starts) ---" % (name, r["all_rows"]["n"], r["n_starts"]))
        for label in ("all_rows", "feasible_rows"):
            d = r[label]
            print("  %-14s n=%-6d median %+.6f  IQR %.6f [%+.6f, %+.6f]  min %+.6f  max %+.6f"
                  % (label, d["n"], d["median"], d["iqr"], d["q1"], d["q3"], d["min"], d["max"]))
        for label in ("across_starts_of_per_start_mean", "across_starts_of_per_start_median"):
            d = r[label]
            print("  %-34s median %+.6f  IQR %.6f  min %+.6f  max %+.6f"
                  % (label, d["median"], d["iqr"], d["min"], d["max"]))


# ---------------------------------------------------------------- B4 attainment


def b4(spaces):
    """Which of the three terms attains the minimum. Ties are their own
    categories, never folded into one property (B4 is explicit about this)."""
    out = {}
    for name, rows in spaces.items():
        res = {}
        for subset, keep in (("all_rows", lambda r: True),
                             ("feasible_rows", lambda r: r["stored_feasible"])):
            counts = defaultdict(int)
            n = 0
            for r in rows:
                if not keep(r):
                    continue
                n += 1
                vals = {"nf": r["m_nf"], "sol": r["m_sol"], "hem": r["m_hem"]}
                lo = min(vals.values())
                winners = tuple(sorted(k for k, v in vals.items() if v == lo))
                counts["+".join(winners)] += 1
            res[subset] = {
                "n": n,
                "counts": dict(sorted(counts.items())),
                "fractions": {k: v / n for k, v in sorted(counts.items())} if n else {},
            }
        out[name] = res
    return out


def print_b4(res):
    print("\n" + "=" * 78)
    print("B4  MINIMUM-ATTAINMENT FRACTIONS BY PROPERTY (ties reported separately)")
    print("=" * 78)
    for name, r in res.items():
        print("\n--- %s space ---" % name)
        for subset in ("all_rows", "feasible_rows"):
            d = r[subset]
            print("  %s (n=%d):" % (subset, d["n"]))
            for k, v in d["fractions"].items():
                tag = "  <- TIE" if "+" in k else ""
                print("      %-12s %7d  %.6f%s" % (k, d["counts"][k], v, tag))


# ---------------------------------------------------------------- B6 per-residue / per-position


def b6(sub_rows, start_margin):
    """Per-residue and per-position tables on the substitution space, ranked by
    mean delta-margin. The feasible-fraction column is unaffected by the metric
    change and is carried along for comparison with the existing ranking."""
    def build(keyfn, label):
        g = defaultdict(list)
        for r in sub_rows:
            g[keyfn(r)].append(r)
        tab = []
        for k, v in g.items():
            dm = [r["m"] - start_margin[r["seq_id"]] for r in v]
            tab.append({
                label: k,
                "n": len(v),
                "feasible_fraction": sum(1 for r in v if r["stored_feasible"]) / len(v),
                "mean_dmargin": sum(dm) / len(dm),
                "median_dmargin": quantile(sorted(dm), 0.50),
                "mean_dm_nf": sum(r["m_nf"] - start_margin["nf:" + r["seq_id"]] for r in v) / len(v),
                "mean_dm_sol": sum(r["m_sol"] - start_margin["sol:" + r["seq_id"]] for r in v) / len(v),
                "mean_dm_hem": sum(r["m_hem"] - start_margin["hem:" + r["seq_id"]] for r in v) / len(v),
            })
        tab.sort(key=lambda d: -d["mean_dmargin"])
        for i, d in enumerate(tab, 1):
            d["rank_by_dmargin"] = i
        byfeas = sorted(tab, key=lambda d: -d["feasible_fraction"])
        for i, d in enumerate(byfeas, 1):
            d["rank_by_feasible_fraction"] = i
        return tab

    return {
        "per_residue": build(lambda r: r["to"], "residue"),
        "per_position": build(lambda r: r["position"], "position"),
    }


def print_b6(res):
    print("\n" + "=" * 78)
    print("B6  PER-RESIDUE AND PER-POSITION, RANKED BY MEAN DELTA-MARGIN")
    print("=" * 78)
    print("ranked by mean dmargin; feasible_fraction column unchanged by the metric change")
    for name, key in (("per_residue", "residue"), ("per_position", "position")):
        tab = res[name]
        print("\n--- %s ---" % name)
        print("%-4s %-9s %7s %12s %14s %14s %12s %12s %12s"
              % ("rk", key, "n", "feas_frac", "mean_dmargin", "median_dmarg",
                 "d_nf", "d_sol", "d_hem"))
        for d in tab:
            print("%-4d %-9s %7d %12.4f %+14.6f %+14.6f %+12.6f %+12.6f %+12.6f"
                  % (d["rank_by_dmargin"], d[key], d["n"], d["feasible_fraction"],
                     d["mean_dmargin"], d["median_dmargin"],
                     d["mean_dm_nf"], d["mean_dm_sol"], d["mean_dm_hem"]))
        print("  (feasible-fraction ranking, for comparison: %s)"
              % ", ".join("%s %.4f" % (d[key], d["feasible_fraction"])
                          for d in sorted(tab, key=lambda x: -x["feasible_fraction"])[:3]))


def start_margins(neigh_dir):
    """Recover each start's own scores from the stored deltas in
    neighbours.jsonl, then its margin. Returns a dict with the start margin
    under `seq_id` and each per-property start distance under `<prop>:seq_id`.
    Verifies that every row of a start agrees on the recovered start scores."""
    out = {}
    seen = {}
    for r in read_jsonl(os.path.join(neigh_dir, "neighbours.jsonl")):
        sol = r["solubility"] - r["d_solubility"]
        nf = r["nonfouling"] - r["d_nonfouling"]
        hem = r["hemolysis"] - r["d_hemolysis"]
        key = r["seq_id"]
        if key in seen:
            prev = seen[key]
            # float reconstruction is not bit-exact; require agreement to 1e-9
            if max(abs(prev[0] - sol), abs(prev[1] - nf), abs(prev[2] - hem)) > 1e-9:
                sys.exit("start scores for %s disagree across rows: %r vs %r"
                         % (key, prev, (sol, nf, hem)))
            continue
        seen[key] = (sol, nf, hem)
        d, m = margins(sol, nf, hem)
        out[key] = m
        out["nf:" + key] = d["nf"]
        out["sol:" + key] = d["sol"]
        out["hem:" + key] = d["hem"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neigh_dir")
    ap.add_argument("agg_dir")
    ap.add_argument("--gate-only", action="store_true")
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv",
                    help="per-candidate rows: m plus the three per-property margins (B5)")
    args = ap.parse_args()

    sub, indel = load_space(args.neigh_dir, args.agg_dir)
    rows = sub + indel

    bad_sign, bad_rule = gate(rows)
    passed = report_gate(rows, bad_sign, bad_rule)

    census = boundary_census(rows)
    print("\nboundary census (rows sitting exactly on a threshold):")
    print("  %s" % (census if census else "none"))

    if not passed:
        print("\nB2 did not pass; stopping before any B3-B9 number is computed.")
        return 1
    if args.gate_only:
        return 0

    spaces = {"SUB": sub, "VAR": rows}
    r3 = b3(spaces)
    print_b3(r3)
    r4 = b4(spaces)
    print_b4(r4)
    sm = start_margins(args.neigh_dir)
    r6 = b6(sub, sm)
    print_b6(r6)

    if args.out_csv:
        cols = ["space", "seq_id", "pool", "start_seq", "candidate", "edit_type",
                "from", "to", "position", "sol", "nf", "hem", "S",
                "stored_feasible", "m_nf", "m_sol", "m_hem", "m"]
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in cols})
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
                    "thresholds": {
                        "t_nf": scoring.NF_MIN,
                        "t_sol": scoring.SOL_MIN,
                        "t_hem": scoring.HEM_MAX,
                    },
                    "n_sub": len(sub),
                    "n_indel": len(indel),
                    "n_union": len(rows),
                    "gate_b2_disagreeing_rows": len(bad_sign),
                    "gate_scoring_rule_disagreeing_rows": len(bad_rule),
                    "boundary_census": census,
                    "b3_distributions": r3,
                    "b4_attainment": r4,
                    "b6_tables": r6,
                    "start_margins": {k: v for k, v in sm.items() if ":" not in k},
                },
                fh,
                indent=2,
            )
        print("\nwrote %s" % args.out_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
