"""D3: the free random-proposal floor at t_nf = 0.60, predicted against observed.

Read-only. Reads each random-control run's results.json plus the committed
sweep output; loads no model, calls no LLM, warms no cache, writes nothing
under experiments/.../runs/.

The gate (D3, pre-registered in AUDIT 57.5): if observed and predicted diverge
materially, STOP and report rather than proceeding to the 12 LLM runs.

Two closed forms are reported, because they disagree and the plan quotes both
for the 0.5 condition ("50.2 predicted / 49.9 observed at pooled p, 46.19 on
the per-start form"):

  per-start   sum_i [ 1 - (1 - p_i)^k ]      p_i = start i's own feasible
                                             fraction of its distance-1
                                             substitution neighbourhood
  pooled-p    n * [ 1 - (1 - p_pool)^k ]     p_pool = feasible fraction over
                                             all candidates pooled

Both model k independent draws from the START's distance-1 neighbourhood. The
arm being measured is NOT that: it moves its parent on every acceptance, so it
can walk to distance 2 and beyond. This script therefore also reports the
hamming distance of each feasible endpoint from its start, which is what shows
whether the closed form is the right model at this threshold.

Usage:
  python d3_floor_v1.py <runs_root> <sweep_json> --t-nf 0.60 --prefix rc060_v1_73_s
"""

import argparse
import collections
import json
import os
import statistics
import sys


def hamming(a, b):
    return sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))


def closed_forms(sweep_path, t_nf, k):
    with open(sweep_path, "r", encoding="utf-8") as fh:
        sw = json.load(fh)
    pts = sw["sweeps"]["N"]["points"]
    hit = [p for p in pts if abs(p["value"] - t_nf) < 1e-9]
    if not hit:
        sys.exit("no sweep grid point at t_nf=%.2f" % t_nf)
    p = hit[0]
    n = sw["n_starts"]
    pool = p["sub_pooled_rate"]
    return {
        "n_starts": n,
        "k": k,
        "sub_pooled_rate": pool,
        "sub_per_start_mean": p["sub_per_start_mean"],
        "per_start_closed_form": p["rand5_sub"],
        "pooled_p_closed_form": n * (1.0 - (1.0 - pool) ** k),
        "ceiling_d1_sub": p["ceiling_d1_sub"],
        "N_sub_empty": p["N_sub_empty"],
        "N_both_empty": p["N_both_empty"],
        "sub_feasible": p["sub_feasible"],
    }


def load_runs(runs_root, prefix, seeds):
    out = {}
    for s in seeds:
        path = os.path.join(runs_root, "%s%d" % (prefix, s), "results.json")
        if not os.path.exists(path):
            sys.exit("missing run: %s" % path)
        with open(path, "r", encoding="utf-8") as fh:
            out[s] = json.load(fh)["rows"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs_root")
    ap.add_argument("sweep_json")
    ap.add_argument("--t-nf", type=float, required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--empty1-from", dest="empty1_csv",
                    help="enumeration CSV, to identify starts with no feasible "
                         "distance-1 substitution at this t_nf")
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    seeds = list(range(args.seeds))
    runs = load_runs(args.runs_root, args.prefix, seeds)
    cf = closed_forms(args.sweep_json, args.t_nf, args.k)

    observed = [sum(1 for r in runs[s] if r["final_feasible"]) for s in seeds]
    mean_obs = statistics.mean(observed)

    print("=" * 78)
    print("D3  RANDOM-PROPOSAL FLOOR AT t_nf = %.2f" % args.t_nf)
    print("=" * 78)
    print("runs: %s%s..%d   seeds: %d   cap k = %d" % (args.prefix, seeds[0], seeds[-1], len(seeds), args.k))
    print()
    print("observed feasible per seed: %s" % observed)
    print("  mean %.2f   median %.1f   min %d   max %d   sd %.2f"
          % (mean_obs, statistics.median(observed), min(observed), max(observed),
             statistics.stdev(observed)))
    print()
    print("predicted (per-start closed form)  %.4f" % cf["per_start_closed_form"])
    print("predicted (pooled-p closed form)   %.4f" % cf["pooled_p_closed_form"])
    print()
    for label, pred in (("per-start", cf["per_start_closed_form"]),
                        ("pooled-p", cf["pooled_p_closed_form"])):
        d = mean_obs - pred
        print("observed - predicted (%-9s) = %+.2f starts  (%+.1f%% of predicted)"
              % (label, d, 100.0 * d / pred))
    print()
    print("context: ceiling_d1_sub %d of %d, N_sub_empty %d, N_both_empty %d, "
          "sub_feasible %d, poolSUB %.6f, meanSUB %.6f"
          % (cf["ceiling_d1_sub"], cf["n_starts"], cf["N_sub_empty"], cf["N_both_empty"],
             cf["sub_feasible"], cf["sub_pooled_rate"], cf["sub_per_start_mean"]))

    # Why the closed form can be the wrong model: the arm moves its parent.
    dist = collections.Counter()
    for s in seeds:
        for r in runs[s]:
            if r["final_feasible"]:
                dist[hamming(r["start_seq"], r["final_seq"])] += 1
    total = sum(dist.values())
    print()
    print("feasible endpoints by hamming distance from their start (all seeds):")
    for d in sorted(dist):
        print("   distance %d : %5d   %.1f%%" % (d, dist[d], 100.0 * dist[d] / total))
    beyond = sum(v for d, v in dist.items() if d > 1)
    print("   distance >= 2 : %d of %d = %.1f%% of all feasible endpoints"
          % (beyond, total, 100.0 * beyond / total))
    print()
    print("Both closed forms model k draws from the START's distance-1 neighbourhood.")
    print("Any endpoint at distance >= 2 is outside what they model.")

    empty1 = None
    rescued = {}
    if args.empty1_csv:
        import csv
        feas1 = collections.Counter()
        starts = set()
        with open(args.empty1_csv, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["space"] != "sub":
                    continue
                starts.add(r["seq_id"])
                if (float(r["nf"]) >= args.t_nf and float(r["sol"]) >= 0.50
                        and float(r["hem"]) <= 0.50):
                    feas1[r["seq_id"]] += 1
        empty1 = sorted(s for s in starts if feas1[s] == 0)
        by_d = collections.Counter()
        for s in seeds:
            for r in runs[s]:
                if r["final_feasible"] and r["seq_id"] in set(empty1):
                    by_d[hamming(r["start_seq"], r["final_seq"])] += 1
                    rescued.setdefault(r["seq_id"], 0)
                    rescued[r["seq_id"]] += 1
        print()
        print("starts with NO feasible distance-1 substitution at t_nf=%.2f: %d"
              % (args.t_nf, len(empty1)))
        print("  feasible endpoints from those starts: %d, by distance: %s"
              % (sum(by_d.values()), dict(sorted(by_d.items()))))
        print("  distinct such starts reached feasibility anyway: %d of %d"
              % (len(rescued), len(empty1)))
        print("  -> %s" % sorted(rescued))
        print()
        print("A start in that set CANNOT be solved by any distance-1 substitution, so every")
        print("one of these is proof the arm left the neighbourhood the closed form models.")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "t_nf": args.t_nf,
                "k": args.k,
                "runs": ["%s%d" % (args.prefix, s) for s in seeds],
                "observed_per_seed": observed,
                "observed_mean": mean_obs,
                "observed_median": statistics.median(observed),
                "observed_sd": statistics.stdev(observed),
                "closed_forms": cf,
                "delta_vs_per_start": mean_obs - cf["per_start_closed_form"],
                "delta_vs_pooled_p": mean_obs - cf["pooled_p_closed_form"],
                "feasible_endpoints_by_hamming_distance": dict(sorted(dist.items())),
                "distance_ge_2_share": beyond / total,
                "distance1_empty_starts": empty1,
                "distance1_empty_starts_reaching_feasible": dict(sorted(rescued.items())),
            }, fh, indent=2)
        print("\nwrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
