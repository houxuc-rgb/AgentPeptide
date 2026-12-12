"""C2: in-distribution check against each task's training data, length first.

PART OF AN INDEPENDENCE CHECK / PROXY-ROBUSTNESS ANALYSIS.
NOT an external validation metric. This leg asks whether the in-loop predictor
is being queried inside or outside the length regime it was trained on. It says
nothing about whether any peptide has a predicted property; this paper does not
validate design quality and experimental measurement remains owed (#10).
See AUDIT 60.

What this script CAN and CANNOT do, stated rather than blurred:

  CAN   report the length distribution of every sequence this work scores, and
        the fraction falling below a training minimum SUPPLIED AS A PARAMETER.
  CANNOT do the per-sequence comparison against the IN-LOOP predictor's own
        training files. Those are not obtainable: they are not in this
        repository (data/ holds only benchmark_V1 and the 73-start file) and
        not distributed with the released checkpoints (which carry only
        model.pt, network.py and a config.yaml recording no length limit).
        No estimate is substituted for that.

  PARTLY CAN, via --dashboard-data: peptide-dashboard ships the training
        corpora it used, and C3 states its models are trained on the SAME
        datasets as the in-loop predictor. That gives real training length
        distributions one step removed -- the same corpora as packaged by a
        third party, not the in-loop predictor's own files. Labelled as such
        everywhere it is reported, and never as the in-loop training set.

Training minima are PARAMETERS, never defaults baked into this file, so that no
number enters a result without having been passed in deliberately. The
solubility range (PROSO II, 18-198) is being verified against the primary
source separately and is not re-derived here.

Usage:
  python c2_indistribution_v1.py --starts ... --arms ... --enumeration ...
      --task-min sol=18 --task-min nf=2 [--task-min hem=<n>] [--json out.json]
"""

import argparse
import collections
import csv
import json
import os
import statistics
import sys

TERMINOLOGY = ("independence check / proxy-robustness analysis; "
               "NOT an external validation metric (AUDIT 60.1)")

# Descriptive facts about each training corpus, carried as citations only.
# No length minimum is hard-coded here: minima arrive via --task-min.
CORPORA = {
    "sol": {"corpus": "PROSO II",
            "note": "length range reported as 18-198 residues; being verified "
                    "against the primary source separately (not re-derived here)"},
    "nf": {"corpus": "nonfouling training set",
           "note": "the '2-20 residues' figure is the model card's RECOMMENDED-USE "
                   "range, not the training range; the packaged training data has "
                   "minimum length 5 (positives 5-11)"},
    "hem": {"corpus": "DBAASPv3",
            "note": "9,316 sequences, 19.6% hemolytic. The earlier description "
                    "'typical lengths well above those scored here' is CONTRADICTED by "
                    "the packaged data: minimum length 1, median 17, and 23.7% of it at "
                    "or below length 12, so it covers this length regime best of the three"},
}


def lengths_by_group(starts_path, arms_path, enum_path):
    groups = collections.OrderedDict()
    with open(starts_path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    groups["starts"] = [len(s["sequence"].strip()) for s in doc["starts"]]

    term = collections.defaultdict(list)
    with open(arms_path, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            term["terminal:" + r["arm"]].append(len(r["final_seq"].strip()))
    for k in sorted(term):
        groups[k] = term[k]

    feas, allrows = [], []
    with open(enum_path, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n = len(r["candidate"].strip())
            allrows.append(n)
            if r["stored_feasible"] in ("True", "true", "1"):
                feas.append(n)
    groups["enumeration_all"] = allrows
    groups["enumeration_feasible"] = feas
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--enumeration", required=True)
    ap.add_argument("--task-min", action="append", default=[], metavar="TASK=N",
                    help="training-set minimum length for a task, e.g. sol=18. "
                         "Omit a task to have it reported as NOT AVAILABLE.")
    ap.add_argument("--dashboard-data", default=None,
                    help="peptide-dashboard ml/data directory. C3 states those models are "
                         "trained on the SAME datasets as the in-loop predictor, so these "
                         "files give the actual training length distributions. They are the "
                         "datasets AS PACKAGED BY peptide-dashboard, not the in-loop "
                         "predictor's own training files, which remain unobtainable.")
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    mins = {}
    for item in args.task_min:
        if "=" not in item:
            sys.exit("--task-min must be TASK=N")
        t, v = item.split("=", 1)
        if t not in CORPORA:
            sys.exit("unknown task %r; known: %s" % (t, ", ".join(CORPORA)))
        mins[t] = int(v)

    groups = lengths_by_group(args.starts, args.arms, args.enumeration)

    # The pooled denominator must NOT sum every group: enumeration_feasible is a
    # SUBSET of enumeration_all, so adding both counts those rows twice. The
    # additive groups are the starts, the arm endpoints and the full
    # enumeration; enumeration_feasible is a non-additive view of part of it.
    SUBSET_OF_ANOTHER_GROUP = ("enumeration_feasible",)
    additive = [k for k in groups if k not in SUBSET_OF_ANOTHER_GROUP]
    every = [n for k in additive for n in groups[k]]
    every_double_counted = [n for v in groups.values() for n in v]

    print("=" * 84)
    print("C2  IN-DISTRIBUTION CHECK AGAINST EACH TASK'S TRAINING DATA (length first)")
    print("=" * 84)
    print(TERMINOLOGY)
    print()
    print("PER-SEQUENCE DISTRIBUTIONAL CHECK: **NOT DONE**.")
    print("  The training sets are not obtainable here -- not in this repository and not")
    print("  shipped with the released checkpoints (model.pt / network.py / config.yaml,")
    print("  the last recording no length limit). Ranges are taken from the papers, as C2")
    print("  directs, and no estimate is substituted for the check that was not run.")
    print()

    print("-" * 84)
    print("LENGTH DISTRIBUTION OF EVERYTHING THIS WORK SCORES")
    print("-" * 84)
    print("%-26s %7s %6s %6s %8s %8s" % ("group", "n", "min", "max", "mean", "median"))
    for name, v in groups.items():
        print("%-26s %7d %6d %6d %8.3f %8.1f"
              % (name, len(v), min(v), max(v), statistics.mean(v), statistics.median(v)))
    print("%-26s %7d %6d %6d %8.3f %8.1f"
          % ("ALL SCORED (pooled)", len(every), min(every), max(every),
             statistics.mean(every), statistics.median(every)))
    print()
    hist = collections.Counter(every)
    print("pooled length histogram: %s"
          % ", ".join("%d:%d" % (k, hist[k]) for k in sorted(hist)))

    print()
    print("-" * 84)
    print("FRACTION OF SCORED SEQUENCES BELOW EACH TASK'S TRAINING MINIMUM")
    print("-" * 84)
    results = {}
    for task in ("sol", "nf", "hem"):
        c = CORPORA[task]
        print("\n%s  (%s)" % (task, c["corpus"]))
        print("   %s" % c["note"])
        if task not in mins:
            print("   training minimum: NOT AVAILABLE as a citable value here")
            print("   -> fraction below minimum: NOT COMPUTED (no estimate substituted)")
            results[task] = {"corpus": c["corpus"], "note": c["note"],
                             "training_min": None, "fraction_below": None,
                             "status": "not computed: no citable training minimum available"}
            continue
        m = mins[task]
        per_group = {}
        for name, v in groups.items():
            below = sum(1 for n in v if n < m)
            per_group[name] = {"n": len(v), "below": below, "fraction": below / len(v)}
        tot_below = sum(1 for n in every if n < m)
        print("   training minimum: %d residues (supplied)" % m)
        print("   %-26s %7s %8s %10s" % ("group", "n", "below", "fraction"))
        for name, d in per_group.items():
            print("   %-26s %7d %8d %10.4f" % (name, d["n"], d["below"], d["fraction"]))
        print("   %-26s %7d %8d %10.4f"
              % ("ALL SCORED (pooled)", len(every), tot_below, tot_below / len(every)))
        results[task] = {"corpus": c["corpus"], "note": c["note"], "training_min": m,
                         "per_group": per_group,
                         "fraction_below_pooled": tot_below / len(every),
                         "n_below_pooled": tot_below, "n_pooled": len(every),
                         "status": "computed from a supplied training minimum"}

    # ---- actual training length distributions, where obtainable
    training = {}
    if args.dashboard_data:
        import numpy as np
        print()
        print("-" * 84)
        print("ACTUAL TRAINING LENGTH DISTRIBUTIONS (peptide-dashboard packaging)")
        print("-" * 84)
        print("These are the datasets AS PACKAGED BY peptide-dashboard, whose models C3")
        print("states are trained on the SAME datasets as the in-loop predictor. They are")
        print("NOT the in-loop predictor's own training files, which remain unobtainable,")
        print("so this is a check against the same corpora, one step removed.")
        print()
        spec = {"hem": [("hemo-positive", None), ("hemo-negative", None)],
                "nf": [("human-positive", None), ("human-negative", "seqs")],
                "sol": [("soluble", None), ("insoluble", None)]}
        our_max = max(every)
        for task, parts in spec.items():
            lens = []
            for fname, key in parts:
                p = os.path.join(args.dashboard_data, fname + ".npz")
                if not os.path.exists(p):
                    lens = None
                    break
                z = np.load(p, allow_pickle=False)
                a = z[key or z.files[0]]
                lens.append((a != 0).sum(axis=1))
            if lens is None:
                print("  %-5s training files not found; skipped" % task)
                continue
            pos, neg = lens
            both = np.concatenate([pos, neg])
            in_our_range = int((both <= our_max).sum())
            training[task] = {
                "n_positive": int(len(pos)), "n_negative": int(len(neg)),
                "n_total": int(len(both)),
                "positive_min": int(pos.min()), "positive_max": int(pos.max()),
                "negative_min": int(neg.min()), "negative_max": int(neg.max()),
                "overall_min": int(both.min()), "overall_max": int(both.max()),
                "median": float(np.median(both)),
                "n_at_or_below_our_max": in_our_range,
                "fraction_at_or_below_our_max": in_our_range / len(both),
                "our_max_scored_length": int(our_max),
            }
            t = training[task]
            print("  %-5s n=%d (pos %d, neg %d)  pos %d-%d  neg %d-%d  overall %d-%d  median %.0f"
                  % (task, t["n_total"], t["n_positive"], t["n_negative"],
                     t["positive_min"], t["positive_max"], t["negative_min"],
                     t["negative_max"], t["overall_min"], t["overall_max"], t["median"]))
            print("        training sequences at length <= %d (our longest scored): "
                  "%d of %d = %.4f"
                  % (our_max, in_our_range, t["n_total"], t["fraction_at_or_below_our_max"]))

    print()
    print("-" * 84)
    print("READING (pre-registered, AUDIT 60.6)")
    print("-" * 84)
    print("The nonfouling match is itself a finding to report: it is consistent with")
    print("nonfouling being the only constraint that behaves informatively. Where a task is")
    print("scored far below its training minimum, the predictor is being queried outside")
    print("the regime it was fitted on, which is a statement about the PROXY, not about")
    print("the peptides. #10 remains owed.")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "terminology": TERMINOLOGY,
                "per_sequence_check_done": False,
                "per_sequence_check_note":
                    "training sets not obtainable: absent from this repository and not "
                    "shipped with the released checkpoints; ranges taken from the papers, "
                    "no estimate substituted",
                "length_by_group": {k: {"n": len(v), "min": min(v), "max": max(v),
                                        "mean": statistics.mean(v),
                                        "median": statistics.median(v)}
                                    for k, v in groups.items()},
                "pooled_length_histogram": {str(k): hist[k] for k in sorted(hist)},
                "tasks": results,
            }, fh, indent=2)
        print("\nwrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
