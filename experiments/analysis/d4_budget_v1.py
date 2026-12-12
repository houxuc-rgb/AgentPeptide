"""D4 budget accounting for the random-proposal arm: k_i, its distribution, and the cap.

Read-only over `experiments/feedback_refine/runs/<run>/trace.jsonl`.  No model is
loaded, no LLM is called, nothing is written back into any run directory.

Why this exists as its own script: the D3 floor decision rests on whether the arm
that produced 36.80 respected the common prospective cap.  If any peptide evaluated
more than k = 5 distinct candidates, the two arms would not be on a common budget and
the empirical floor could not be used as the D5 comparator at all.

k_i, exactly as D4 defines it
-----------------------------
  * distinct candidate sequences EVALUATED for that peptide,
  * EXCLUDING the start,
  * rejected candidates count,
  * re-proposing an already-evaluated sequence does NOT count.

So k_i is a count of distinct sequences, not of evaluate events.  Both are reported,
because their difference is exactly the revisit count and a silent divergence between
them would mean the revisit rule is not doing what it claims.

The start evaluation is identified structurally (`parent_seq is None`), not by
position, and any candidate equal to the start sequence is excluded as well.

Wording constraint carried from the planning document: a distance-1 "ceiling" bounds
SINGLE-SHOT EXHAUSTIVE search only.  This arm moves the parent on every acceptance and
is not bounded by it, so neither word appears here unqualified.

Usage:
  python experiments/analysis/d4_budget_v1.py --cap 5 \
      --condition nf060=rc060_v1_73_s0,...,rc060_v1_73_s9 \
      --condition nf050=rc_v1_73_s0,...,rc_v1_73_s9 \
      [--json out.json]
"""

import argparse
import collections
import json
import os
import statistics
import sys
from pathlib import Path

from experiments.harness import scoring

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments" / "feedback_refine" / "runs"


def read_trace(run):
    """{seq_id: {"start": seq, "evals": [candidate, ...]}} from one run's trace."""
    path = RUNS / run / "trace.jsonl"
    if not path.exists():
        sys.exit("no trace for run %r at %s" % (run, path))
    per = collections.defaultdict(lambda: {"start": None, "evals": []})
    stops = collections.Counter()
    llm = 0
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit("%s:%d: bad JSON: %s" % (path, ln, exc))
            ev = j.get("event")
            sid = j.get("seq_id")
            llm = max(llm, j.get("llm_calls_cumulative") or 0)
            if ev == "evaluate":
                if j.get("parent_seq") is None:
                    per[sid]["start"] = j["candidate_seq"]
                else:
                    per[sid]["evals"].append(j["candidate_seq"])
            elif ev == "stop":
                stops[j.get("stop_reason")] += 1
    return per, stops, llm


def per_run(run, cap):
    per, stops, llm = read_trace(run)
    ks = {}
    revisits = 0
    rows = 0
    for sid, rec in sorted(per.items()):
        start = rec["start"]
        evals = [c for c in rec["evals"] if c != start]
        rows += len(evals)
        distinct = list(dict.fromkeys(evals))
        revisits += len(evals) - len(distinct)
        ks[sid] = len(distinct)
    vals = list(ks.values())
    return {
        "run": run,
        "n_peptides": len(ks),
        "sum_k": sum(vals),
        "max_k": max(vals) if vals else 0,
        "min_k": min(vals) if vals else 0,
        "mean_k": statistics.fmean(vals) if vals else 0.0,
        "median_k": statistics.median(vals) if vals else 0,
        "at_cap": sum(1 for v in vals if v == cap),
        "over_cap": sorted(s for s, v in ks.items() if v > cap),
        "evaluate_rows_excl_start": rows,
        "revisited_evaluations": revisits,
        "k_histogram": {str(k): v for k, v in sorted(collections.Counter(vals).items())},
        "stop_reasons": dict(stops),
        "llm_calls": llm,
        "k_per_peptide": ks,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, required=True)
    ap.add_argument("--condition", action="append", required=True,
                    help="label=run1,run2,... (repeatable)")
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    print("=" * 78)
    print("D4 BUDGET ACCOUNTING: k_i AND THE COMMON PROSPECTIVE CAP")
    print("=" * 78)
    print("k_i = distinct candidate sequences evaluated for that peptide, excluding the")
    print("start.  Rejected candidates count; re-proposing an evaluated sequence does not.")
    print("cap = %d, applied per peptide." % args.cap)
    print("thresholds in scoring.py for this invocation: sol>=%.2f nf>=%.2f hem<=%.2f"
          % (scoring.SOL_MIN, scoring.NF_MIN, scoring.HEM_MAX))
    print("(the per-run threshold actually used is recorded in each run's own manifest;")
    print(" this script reads traces only and does not re-score anything)")

    out = {"cap": args.cap, "harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
           "conditions": {}}
    verdicts = []
    for spec in args.condition:
        label, _, runs = spec.partition("=")
        runs = [r for r in runs.split(",") if r.strip()]
        per = [per_run(r, args.cap) for r in runs]

        pooled_ks = []
        for p in per:
            pooled_ks.extend(p["k_per_peptide"].values())
        hist = collections.Counter(pooled_ks)
        block = {
            "runs": runs,
            "n_runs": len(per),
            "per_run": [{k: v for k, v in p.items() if k != "k_per_peptide"} for p in per],
            "sum_k_per_run": [p["sum_k"] for p in per],
            "sum_k_total": sum(p["sum_k"] for p in per),
            "sum_k_mean_per_run": statistics.fmean([p["sum_k"] for p in per]),
            "sum_k_sd_per_run": (statistics.stdev([p["sum_k"] for p in per])
                                 if len(per) > 1 else 0.0),
            "max_k_over_all_runs": max(p["max_k"] for p in per),
            "peptides_over_cap": sorted({s for p in per for s in p["over_cap"]}),
            "revisited_evaluations_total": sum(p["revisited_evaluations"] for p in per),
            "evaluate_rows_total": sum(p["evaluate_rows_excl_start"] for p in per),
            "k_histogram_pooled": {str(k): v for k, v in sorted(hist.items())},
            "k_mean_pooled": statistics.fmean(pooled_ks),
            "at_cap_pooled": sum(1 for v in pooled_ks if v == args.cap),
            "at_cap_fraction": sum(1 for v in pooled_ks if v == args.cap) / len(pooled_ks),
            "llm_calls_total": sum(p["llm_calls"] for p in per),
            "stop_reasons_pooled": dict(sum((collections.Counter(p["stop_reasons"])
                                             for p in per), collections.Counter())),
        }
        out["conditions"][label] = block

        print("\n" + "=" * 78)
        print("CONDITION %s  (%d runs)" % (label, len(per)))
        print("=" * 78)
        hdr = "%-20s %6s %7s %6s %6s %8s %7s %9s" % (
            "run", "n", "sum_k", "max_k", "min_k", "mean_k", "at_cap", "revisits")
        print(hdr)
        print("-" * len(hdr))
        for p in per:
            print("%-20s %6d %7d %6d %6d %8.3f %7d %9d"
                  % (p["run"], p["n_peptides"], p["sum_k"], p["max_k"], p["min_k"],
                     p["mean_k"], p["at_cap"], p["revisited_evaluations"]))
        print("-" * len(hdr))
        print("%-20s %6s %7d %6d %6s %8.3f %7d %9d"
              % ("TOTAL / POOLED", "", block["sum_k_total"], block["max_k_over_all_runs"],
                 "", block["k_mean_pooled"], block["at_cap_pooled"],
                 block["revisited_evaluations_total"]))
        print("\nSigma k_i per run: mean %.2f, sd %.2f, min %d, max %d"
              % (block["sum_k_mean_per_run"], block["sum_k_sd_per_run"],
                 min(block["sum_k_per_run"]), max(block["sum_k_per_run"])))
        print("k_i distribution, pooled over %d peptide-runs:" % len(pooled_ks))
        for k in sorted(hist):
            print("   k_i = %d : %5d  (%.4f)" % (k, hist[k], hist[k] / len(pooled_ks)))
        print("at the cap (k_i = %d): %d of %d = %.4f"
              % (args.cap, block["at_cap_pooled"], len(pooled_ks), block["at_cap_fraction"]))
        print("stop reasons, pooled: %s" % block["stop_reasons_pooled"])
        print("LLM calls across these runs: %d" % block["llm_calls_total"])

        over = block["peptides_over_cap"]
        ok = block["max_k_over_all_runs"] <= args.cap and not over
        verdicts.append((label, ok, block["max_k_over_all_runs"], over))
        print("\nCAP CHECK: max k_i = %d against cap %d -> %s"
              % (block["max_k_over_all_runs"], args.cap, "PASS" if ok else "FAIL"))
        if over:
            print("   peptides over the cap: %s" % over)
        print("revisits are %d, so distinct-sequence counting and evaluate-row counting"
              % block["revisited_evaluations_total"])
        print("   %s" % ("agree exactly" if block["revisited_evaluations_total"] == 0
                         else "differ by that many rows"))

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    for label, ok, mx, over in verdicts:
        print("  %-8s max k_i = %d  -> %s" % (label, mx, "PASS" if ok else "FAIL"))
    if len(verdicts) == 2:
        a, b = out["conditions"][verdicts[0][0]], out["conditions"][verdicts[1][0]]
        print("\nSigma k_i, %s against %s (mean per run): %.2f against %.2f  (%+.2f, %+.1f%%)"
              % (verdicts[0][0], verdicts[1][0], a["sum_k_mean_per_run"],
                 b["sum_k_mean_per_run"],
                 a["sum_k_mean_per_run"] - b["sum_k_mean_per_run"],
                 100 * (a["sum_k_mean_per_run"] / b["sum_k_mean_per_run"] - 1)))
    failed = [v for v in verdicts if not v[1]]
    out["cap_respected"] = not failed
    if failed:
        print("\nAT LEAST ONE CONDITION EXCEEDS THE CAP: the two arms would not be on a")
        print("common budget, so the empirical floor from that condition cannot be used")
        print("as the D5 comparator.  Stop and report.")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2)
        print("\nwrote %s" % args.out_json)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
