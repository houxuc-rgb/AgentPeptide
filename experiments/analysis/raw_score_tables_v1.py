"""Four descriptive tables over the ALREADY-STORED raw predictor scores.

Read-only.  Loads no model, makes no predictor call, makes no LLM call, writes nothing
under any ``runs/`` directory.  Every number below is a summary of values that are already
committed; nothing is re-predicted and no existing output is touched.

Why this script exists.  Four numbers the revision reports had no committed source:

  T1  the feasible fraction of the substitution space keyed on the REMOVED residue.
      ``experiments/analysis/margin_v1.py`` keys its per-residue table on ``r["to"]``
      (margin_v1.py:334), i.e. on the residue INTRODUCED, so its W row (0.0194) is
      "W was introduced", not "W was removed".  The manuscript's "removing W has the
      highest from-residue feasible fraction, 0.49 against a 0.21 baseline" therefore had
      no source at all.  margin_v1.py is NOT modified here -- its sha256 is recorded in
      AUDIT 56.5 -- so this is a separate script over the same committed CSV, which
      already carries the ``from`` column.
  T2  extrema and quantiles of the three raw properties over the 19,236-candidate
      enumeration (maximum hemolysis; solubility median and p90).  No committed output
      reported any extremum or percentile of the raw columns.
  T3  the per-arm standard deviation of the terminal margin, feasible endpoints only.
      ``margin_arms_v1.py`` emits mean/median/q1/q3/IQR/min/max but no sd, so the
      reported "about 0.077" existed only in AUDIT 65.1.
  T4  the insertion-minus-substitution differences at parent lengths 4, 5, 6 and 7,
      computed from the full-precision rates.  The reported +0.366 at parent 4 is what
      subtracting two already-rounded three-place values gives (0.656 - 0.290); the
      full-precision difference is a different number at three places.

Thresholds are never hard-coded: they come from ``experiments/harness/scoring.py``, which
reads the config named by ``AGENTP_HARNESS_CONFIG`` and has no default (CLAUDE.md rule 2).

Inputs are all committed and ``-text`` pinned, so the bytes on disk are the bytes in the
blob; each input's sha256 is gated below.  Run as:

    PYTHONPATH=<repo> AGENTP_HARNESS_CONFIG=experiments/config/harness_released.toml \
        python experiments/analysis/raw_score_tables_v1.py \
            --json results/derived/raw_score_tables_v1_results.json \
            --csv  results/derived/raw_score_tables_v1.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict

from experiments.harness import scoring

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ENUM_CSV = "results/derived/margin_v1_enumerations.csv"
ARMS_CSV = "results/derived/margin_arms_v1.csv"
LTAB_CSV = "results/derived/length_tables_a2.csv"
STARTS = "data/starts_v1_73.json"

# sha256 of each input, as committed.  All four paths are `-text` pinned
# (`results/derived/*` and `data/starts_v1_73.json`), so the worktree bytes equal the blob
# bytes and hashing the file on disk is the same check as hashing the blob.
EXPECT_SHA = {
    ENUM_CSV: "a44ba86a5dec001aacb3cce4b619c4610241df3d207e55cc32e77d028e3ef9cf",
    ARMS_CSV: "14dc3a9cf5a95b7dcad40e27d0c94e72911cf3a07a96f4640011783ae6858464",
    LTAB_CSV: "e564051b108a5368924752bfd8c092194e2d28a4797a93f2433dd3a379ab23b1",
    STARTS: "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039",
}

AA20 = "ACDEFGHIKLMNPQRSTVWY"

GATES: list[tuple[bool, str, object]] = []


def gate(ok: bool, label: str, detail: object) -> None:
    GATES.append((bool(ok), label, detail))


def sha256_file(path: str) -> str:
    with open(os.path.join(REPO, path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def read_csv(path: str) -> list[dict]:
    with open(os.path.join(REPO, path), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ----------------------------------------------------------------------------- quantiles
def quantile_linear(xs_sorted: list[float], q: float) -> float:
    """R type 7 / numpy's default: interpolate between order statistics."""
    n = len(xs_sorted)
    if n == 1:
        return xs_sorted[0]
    h = (n - 1) * q
    lo = int(h)
    hi = min(lo + 1, n - 1)
    return xs_sorted[lo] + (h - lo) * (xs_sorted[hi] - xs_sorted[lo])


def quantile_nearest_rank(xs_sorted: list[float], q: float) -> float:
    """Nearest-rank (no interpolation): the ceil(q*n)-th smallest value."""
    n = len(xs_sorted)
    k = max(1, min(n, -(-int(round(q * n * 1_000_000)) // 1_000_000)))
    return xs_sorted[k - 1]


def describe(xs: list[float]) -> dict:
    s = sorted(xs)
    n = len(s)
    out = {
        "n": n,
        "min": s[0],
        "max": s[-1],
        "mean": statistics.fmean(s),
        "median": statistics.median(s),
        "p10_linear": quantile_linear(s, 0.10),
        "q25_linear": quantile_linear(s, 0.25),
        "q75_linear": quantile_linear(s, 0.75),
        "p90_linear": quantile_linear(s, 0.90),
        "median_nearest_rank": quantile_nearest_rank(s, 0.50),
        "p90_nearest_rank": quantile_nearest_rank(s, 0.90),
    }
    out["sd_sample"] = statistics.stdev(s) if n > 1 else None
    out["sd_population"] = statistics.pstdev(s) if n > 0 else None
    return out


# --------------------------------------------------------------------------------- tables
def table1_by_removed_residue(sub_rows: list[dict]) -> dict:
    """Feasible fraction of the substitution space, keyed on the residue REMOVED."""
    tally: dict[str, list[int]] = {aa: [0, 0] for aa in AA20}
    for r in sub_rows:
        frm = r["from"]
        tally[frm][0] += 1
        if r["stored_feasible"] == "True":
            tally[frm][1] += 1
    rows = []
    for aa in AA20:
        n, feas = tally[aa]
        rows.append({
            "removed_residue": aa,
            "n": n,
            "feasible": feas,
            "feasible_rate": (feas / n) if n else None,
        })
    present = [r for r in rows if r["n"] > 0]
    absent = [r["removed_residue"] for r in rows if r["n"] == 0]
    ranked = sorted(present, key=lambda r: -r["feasible_rate"])
    pooled_n = sum(r["n"] for r in rows)
    pooled_f = sum(r["feasible"] for r in rows)
    gate(pooled_n == 8683, "T1 rows sum to the 8,683 substitution candidates", pooled_n)
    return {
        "keyed_on": "from (the residue removed); contrast margin_v1.py:334, keyed on to",
        "rows": rows,
        "residues_never_removed": absent,
        "n_residues_present": len(present),
        "pooled": {"n": pooled_n, "feasible": pooled_f, "feasible_rate": pooled_f / pooled_n},
        "ranked_by_rate": [(r["removed_residue"], r["feasible_rate"], r["n"]) for r in ranked],
        "W": next(r for r in rows if r["removed_residue"] == "W"),
    }


def table2_raw_property_distributions(all_rows: list[dict]) -> dict:
    out = {}
    for prop in ("sol", "nf", "hem"):
        out[prop] = describe([float(r[prop]) for r in all_rows])
    sub = [r for r in all_rows if r["space"] == "sub"]
    out["sub_space_only"] = {prop: describe([float(r[prop]) for r in sub])
                             for prop in ("sol", "nf", "hem")}
    return out


def table3_terminal_margin_sd(arm_rows: list[dict]) -> dict:
    """Per-arm sd of the terminal margin, restricted to peptides that ended FEASIBLE."""
    per_run: dict[tuple[str, str], list[float]] = defaultdict(list)
    per_arm: dict[str, list[float]] = defaultdict(list)
    n_rows_by_arm: dict[str, int] = defaultdict(int)
    for r in arm_rows:
        arm = r["arm"]
        n_rows_by_arm[arm] += 1
        if r["final_feasible"] == "True":
            per_run[(arm, r["run"])].append(float(r["m"]))
            per_arm[arm].append(float(r["m"]))
    arms = {}
    for arm in sorted(per_arm):
        runs = {}
        for (a, run), xs in sorted(per_run.items()):
            if a != arm:
                continue
            runs[run] = {
                "n_feasible": len(xs),
                "mean": statistics.fmean(xs),
                "median": statistics.median(xs),
                "sd_sample": statistics.stdev(xs) if len(xs) > 1 else None,
                "sd_population": statistics.pstdev(xs),
            }
        pooled = per_arm[arm]
        arms[arm] = {
            "n_rows": n_rows_by_arm[arm],
            "n_feasible": len(pooled),
            "n_not_feasible": n_rows_by_arm[arm] - len(pooled),
            "per_seed": runs,
            "per_seed_sd_sample_range": [min(v["sd_sample"] for v in runs.values()),
                                         max(v["sd_sample"] for v in runs.values())],
            "pooled": {
                "mean": statistics.fmean(pooled),
                "median": statistics.median(pooled),
                "sd_sample": statistics.stdev(pooled),
                "sd_population": statistics.pstdev(pooled),
            },
        }
    gate(sum(n_rows_by_arm.values()) == 1168, "T3 reads the 1,168 committed arm rows",
         sum(n_rows_by_arm.values()))
    return {
        "restriction": "terminal margin of peptides that ended feasible (final_feasible == True)",
        "note": "both sd conventions are reported: sd_sample is the n-1 divisor, "
                "sd_population the n divisor. They differ in the third decimal here.",
        "arms": arms,
    }


def table4_ins_minus_sub(all_rows: list[dict], ltab_rows: list[dict]) -> dict:
    """ins - sub feasible-rate difference by PARENT length, from full-precision rates."""
    tally: dict[tuple[int, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in all_rows:
        plen = len(r["start_seq"])
        op = r["edit_type"]
        tally[(plen, op)][0] += 1
        if r["stored_feasible"] == "True":
            tally[(plen, op)][1] += 1

    # cross-check the integers against the committed length_tables_a2.csv T3 block.
    # That file abbreviates the operation; the enumeration CSV spells it out.
    OPNAME = {"sub": "substitution", "ins": "insertion", "del": "deletion"}
    t3 = {}
    for r in ltab_rows:
        if r["table"] == "T3":
            t3[(int(r["key"]), OPNAME[r["operation"]])] = (int(r["n"]), int(r["feasible"]))
    disagree = []
    for key, (n, f) in sorted(t3.items()):
        mine = tuple(tally[key])
        if mine != (n, f):
            disagree.append({"key": list(key), "length_tables_a2": [n, f], "here": list(mine)})
    gate(not disagree, "T4 per-parent-length counts equal the committed length_tables_a2 T3 block",
         "%d disagreements over %d cells%s"
         % (len(disagree), len(t3),
            "" if not disagree else ": " + json.dumps(disagree)))

    rows = []
    for plen in (4, 5, 6, 7):
        sn, sf = tally[(plen, "substitution")]
        inn, inf = tally[(plen, "insertion")]
        sub_rate = sf / sn
        ins_rate = inf / inn
        diff = ins_rate - sub_rate
        rows.append({
            "parent_length": plen,
            "sub_n": sn, "sub_feasible": sf, "sub_rate_full": sub_rate,
            "ins_n": inn, "ins_feasible": inf, "ins_rate_full": ins_rate,
            "ins_minus_sub_full": diff,
            "ins_minus_sub_3dp": round(diff, 3),
            "ins_minus_sub_4dp": round(diff, 4),
            # what you get if you round each rate to 3dp BEFORE subtracting
            "rates_rounded_3dp_then_subtracted": round(round(ins_rate, 3) - round(sub_rate, 3), 3),
            # and to 4dp first, which is the precision length_tables_a2 prints
            "rates_rounded_4dp_then_subtracted": round(round(ins_rate, 4) - round(sub_rate, 4), 4),
        })
    return {
        "method": "rates computed as feasible/n in full precision, then subtracted. The "
                  "rates_rounded_* columns show what pre-rounding the rates does instead.",
        "rows": rows,
        "disagreements_with_length_tables_a2": disagree,
    }


# ----------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    cfg_env = os.environ.get("AGENTP_HARNESS_CONFIG")
    print("=" * 78)
    print("FOUR DESCRIPTIVE TABLES OVER THE STORED RAW SCORES")
    print("=" * 78)
    print("read-only: no model loaded, no predictor call, no LLM call, no runs/ write")
    print("harness config: %s" % cfg_env)
    print()

    for path, expect in EXPECT_SHA.items():
        got = sha256_file(path)
        gate(got == expect, "input unchanged: %s" % path, got)

    gate(scoring.SOL_MIN == 0.5 and scoring.NF_MIN == 0.5 and scoring.HEM_MAX == 0.5,
         "thresholds from scoring.py are the pre-registered 0.50 on all three",
         {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN, "hem_max": scoring.HEM_MAX})
    gate(scoring.PREDICTOR == "released" and scoring.HEMOLYSIS_SCALE == "prob",
         "predictor/scale as released", (scoring.PREDICTOR, scoring.HEMOLYSIS_SCALE))

    all_rows = read_csv(ENUM_CSV)
    arm_rows = read_csv(ARMS_CSV)
    ltab_rows = read_csv(LTAB_CSV)
    with open(os.path.join(REPO, STARTS), encoding="utf-8") as fh:
        starts = json.load(fh)

    sub_rows = [r for r in all_rows if r["space"] == "sub"]
    ins_rows = [r for r in all_rows if r["edit_type"] == "insertion"]
    del_rows = [r for r in all_rows if r["edit_type"] == "deletion"]
    gate(len(all_rows) == 19236, "enumeration is the 19,236-row union", len(all_rows))
    gate(len(sub_rows) == 8683, "substitution rows == 8,683", len(sub_rows))
    gate(len(ins_rows) == 10143 and len(del_rows) == 410,
         "indel rows == 10,143 insertions + 410 deletions", (len(ins_rows), len(del_rows)))
    gate(sum(1 for r in all_rows if r["stored_feasible"] == "True") == 4737,
         "union feasible == 4,737", sum(1 for r in all_rows if r["stored_feasible"] == "True"))
    gate(len(starts["starts"]) == 73, "73 starts", len(starts["starts"]))

    # the identity gate every other script in this family runs: re-decide feasibility from
    # the stored raw scores and compare with the stored boolean.
    disagree = sum(1 for r in all_rows
                   if scoring.is_feasible(float(r["sol"]), float(r["nf"]), float(r["hem"]))
                   != (r["stored_feasible"] == "True"))
    gate(disagree == 0, "scoring.is_feasible reproduces stored_feasible on every row",
         "%d/%d rows disagree" % (disagree, len(all_rows)))

    t1 = table1_by_removed_residue(sub_rows)
    t2 = table2_raw_property_distributions(all_rows)
    t3 = table3_terminal_margin_sd(arm_rows)
    t4 = table4_ins_minus_sub(all_rows, ltab_rows)

    print("=" * 78)
    print("GATES")
    print("=" * 78)
    for ok, label, detail in GATES:
        print("[%s] %s" % ("PASS" if ok else "FAIL", label))
        print("        %s" % (detail,))
    bad = [g for g in GATES if not g[0]]
    print()
    print("%d/%d checks pass." % (len(GATES) - len(bad), len(GATES)))
    if bad:
        print("GATE FAILURE -- refusing to report numbers.")
        return 1
    print()

    print("=" * 78)
    print("T1  feasible rate of the SUBSTITUTION space by the residue REMOVED")
    print("=" * 78)
    print("margin_v1.py:334 keys its per-residue table on the residue INTRODUCED (r['to']).")
    print("This table keys on r['from'].  The two answer different questions and the")
    print("manuscript's 'removing W' sentence needs this one.")
    print()
    print("pooled substitution-space feasible rate (the baseline to compare against): %.6f"
          % t1["pooled"]["feasible_rate"])
    print()
    print("removed      n  feasible      rate")
    print("-" * 40)
    for r in sorted(t1["rows"], key=lambda r: (-(r["feasible_rate"] or -1), r["removed_residue"])):
        if r["n"] == 0:
            print("  %s       0         -         -   (never removed in this space)" % r["removed_residue"])
        else:
            print("  %s  %6d    %6d    %.4f" % (r["removed_residue"], r["n"], r["feasible"], r["feasible_rate"]))
    w = t1["W"]
    print()
    print("W specifically: %d of %d = %.6f  (rounds to %.2f)"
          % (w["feasible"], w["n"], w["feasible_rate"], w["feasible_rate"]))
    top = t1["ranked_by_rate"][0]
    print("highest from-residue rate: %s at %.6f" % (top[0], top[1]))
    print("is W the highest? %s" % ("yes" if top[0] == "W" else "NO -- %s is higher" % top[0]))
    print()
    print("two things to carry with this table, so the ranking is not over-read:")
    thin = [r for r in t1["rows"] if 0 < r["n"] < 100]
    print("  * %d of the %d residues that do occur are removed fewer than 100 times (%s),"
          % (len(thin), t1["n_residues_present"],
             ", ".join("%s n=%d" % (r["removed_residue"], r["n"]) for r in thin)))
    print("    so their rates are noisy.  W is not one of them: n = %d." % w["n"])
    if t1["residues_never_removed"]:
        print("  * %s never appears as a removed residue, because no start contains it;"
              % ", ".join(t1["residues_never_removed"]))
        print("    that cell is absent, not zero.")
    print()

    print("=" * 78)
    print("T2  raw predictor values over the 19,236-candidate enumeration")
    print("=" * 78)
    print("quantiles are reported under BOTH conventions; the manuscript does not specify one.")
    print("Agreement at four decimal places depends on the property and quantile:")
    print("  _linear       = interpolate between order statistics (numpy default, R type 7)")
    print("  _nearest_rank = the ceil(q*n)-th smallest value, no interpolation")
    print()
    print("prop        n       min       max      mean    median   p90(lin)  med(near)  p90(near)")
    print("-" * 88)
    for prop in ("sol", "nf", "hem"):
        d = t2[prop]
        print("%-5s %7d  %.6f  %.6f  %.6f  %.6f  %.6f  %.6f  %.6f"
              % (prop, d["n"], d["min"], d["max"], d["mean"], d["median"],
                 d["p90_linear"], d["median_nearest_rank"], d["p90_nearest_rank"]))
    print()
    print("rounded to 4dp (linear / nearest-rank):")
    for prop in ("sol", "nf", "hem"):
        d = t2[prop]
        print("  %-3s median %.4f / %.4f; p90 %.4f / %.4f"
              % (prop, d["median"], d["median_nearest_rank"],
                 d["p90_linear"], d["p90_nearest_rank"]))
    print()
    print("the three the manuscript reports:")
    print("  maximum hemolysis anywhere in the enumeration : %.6f" % t2["hem"]["max"])
    print("  solubility median                             : %.6f (linear) / %.6f (nearest-rank)"
          % (t2["sol"]["median"], t2["sol"]["median_nearest_rank"]))
    print("  solubility p90                                : %.6f (linear) / %.6f (nearest-rank)"
          % (t2["sol"]["p90_linear"], t2["sol"]["p90_nearest_rank"]))
    print()

    print("=" * 78)
    print("T3  sd of the terminal margin per arm, feasible endpoints only")
    print("=" * 78)
    print("margin_arms_v1.py emits no sd; this fills that gap and nothing else.")
    print("Both divisors are given: a single reported 'sd' is ambiguous at this precision.")
    print()
    for arm, d in t3["arms"].items():
        print("--- %s  (%d rows, %d ended feasible, %d did not)"
              % (arm, d["n_rows"], d["n_feasible"], d["n_not_feasible"]))
        print("    run                        n      mean    median   sd(n-1)     sd(n)")
        for run, v in d["per_seed"].items():
            print("    %-22s %5d  %.6f  %.6f  %.6f  %.6f"
                  % (run, v["n_feasible"], v["mean"], v["median"], v["sd_sample"], v["sd_population"]))
        p = d["pooled"]
        print("    %-22s %5d  %.6f  %.6f  %.6f  %.6f"
              % ("POOLED", d["n_feasible"], p["mean"], p["median"], p["sd_sample"], p["sd_population"]))
        print("    per-seed sd(n-1) range: %.6f .. %.6f"
              % (d["per_seed_sd_sample_range"][0], d["per_seed_sd_sample_range"][1]))
        print()

    print("=" * 78)
    print("T4  ins - sub feasible-rate difference by parent length, full precision")
    print("=" * 78)
    print("parent   sub n/feas  sub rate      ins n/feas  ins rate      ins-sub       3dp   pre-round 3dp")
    print("-" * 100)
    for r in t4["rows"]:
        print("%6d  %5d/%-5d  %.10f  %5d/%-5d  %.10f  %+.10f  %+.3f  %+.3f"
              % (r["parent_length"], r["sub_n"], r["sub_feasible"], r["sub_rate_full"],
                 r["ins_n"], r["ins_feasible"], r["ins_rate_full"],
                 r["ins_minus_sub_full"], r["ins_minus_sub_3dp"],
                 r["rates_rounded_3dp_then_subtracted"]))
    print()
    print("pre-rounding the two rates changes the answer at parent length:")
    any_flip = False
    for r in t4["rows"]:
        if r["ins_minus_sub_3dp"] != r["rates_rounded_3dp_then_subtracted"]:
            any_flip = True
            print("  parent %d: full precision -> %+.3f, pre-rounded rates -> %+.3f"
                  % (r["parent_length"], r["ins_minus_sub_3dp"],
                     r["rates_rounded_3dp_then_subtracted"]))
    if not any_flip:
        print("  (none)")
    print()
    print("where the manuscript's +0.366 at parent 4 comes from, for the record:")
    p4 = next(r for r in t4["rows"] if r["parent_length"] == 4)
    print("  full precision        : %.10f - %.10f = %+.10f -> %+.3f"
          % (p4["ins_rate_full"], p4["sub_rate_full"], p4["ins_minus_sub_full"],
             p4["ins_minus_sub_3dp"]))
    print("  the planning document records the parent-4 substitution rate as 0.290, which")
    print("  AUDIT 61.3 already flags as a SECOND rounding of the 4dp value 0.2895; the 3dp")
    print("  rounding of the full-precision rate is 0.289, not 0.290.")
    print("  document path          : 0.656 - 0.290 = %+.3f" % (0.656 - 0.290))
    print("  so +0.366 is three roundings deep, and the full-precision answer is %+.3f."
          % p4["ins_minus_sub_3dp"])
    print()

    results = {
        "harness_config": cfg_env,
        "harness_config_thresholds": {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN,
                                      "hem_max": scoring.HEM_MAX},
        "inputs": {p: sha256_file(p) for p in EXPECT_SHA},
        "gate_checks": [{"pass": ok, "check": label, "detail": str(detail)} for ok, label, detail in GATES],
        "T1_by_removed_residue": t1,
        "T2_raw_property_distributions": t2,
        "T3_terminal_margin_sd": t3,
        "T4_ins_minus_sub_by_parent_length": t4,
    }
    out_json = os.path.join(REPO, args.json) if not os.path.isabs(args.json) else args.json
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(results, fh, indent=1, sort_keys=False)
        fh.write("\n")

    out_csv = os.path.join(REPO, args.csv) if not os.path.isabs(args.csv) else args.csv
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["table", "key_kind", "key", "operation", "n", "feasible",
                    "feasible_rate", "extra_label", "extra_value"])
        for r in t1["rows"]:
            w.writerow(["T1", "removed_residue", r["removed_residue"], "substitution",
                        r["n"], r["feasible"],
                        "" if r["feasible_rate"] is None else repr(r["feasible_rate"]), "", ""])
        for prop in ("sol", "nf", "hem"):
            d = t2[prop]
            for stat in ("min", "max", "mean", "median", "p10_linear", "q25_linear",
                         "q75_linear", "p90_linear", "median_nearest_rank", "p90_nearest_rank"):
                w.writerow(["T2", "property", prop, "", d["n"], "", "", stat, repr(d[stat])])
        for arm, d in t3["arms"].items():
            for run, v in d["per_seed"].items():
                w.writerow(["T3", "run", run, arm, v["n_feasible"], "", "", "sd_sample", repr(v["sd_sample"])])
                w.writerow(["T3", "run", run, arm, v["n_feasible"], "", "", "sd_population", repr(v["sd_population"])])
            w.writerow(["T3", "arm_pooled", arm, arm, d["n_feasible"], "", "", "sd_sample",
                        repr(d["pooled"]["sd_sample"])])
            w.writerow(["T3", "arm_pooled", arm, arm, d["n_feasible"], "", "", "sd_population",
                        repr(d["pooled"]["sd_population"])])
        for r in t4["rows"]:
            w.writerow(["T4", "parent_length", r["parent_length"], "substitution",
                        r["sub_n"], r["sub_feasible"], repr(r["sub_rate_full"]), "", ""])
            w.writerow(["T4", "parent_length", r["parent_length"], "insertion",
                        r["ins_n"], r["ins_feasible"], repr(r["ins_rate_full"]), "", ""])
            w.writerow(["T4", "parent_length", r["parent_length"], "ins_minus_sub",
                        "", "", repr(r["ins_minus_sub_full"]), "rates_rounded_3dp_then_subtracted",
                        repr(r["rates_rounded_3dp_then_subtracted"])])

    print("wrote %s" % args.json)
    print("wrote %s" % args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
