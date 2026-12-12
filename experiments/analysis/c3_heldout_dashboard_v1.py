"""C3: held-out leg A -- peptide-dashboard (Ansari & White, JCIM 2023).

PART OF AN INDEPENDENCE CHECK / PROXY-ROBUSTNESS ANALYSIS.
NOT an external validation metric. See AUDIT 60.

WHAT THIS LEG BUYS, AND WHAT IT DOES NOT:
These bi-LSTM models are trained on the SAME DATASETS as the in-loop
predictor, and this model family is listed among PeptideBERT's own baselines.
So this leg buys MODEL-FAMILY INDEPENDENCE, not data independence. High
agreement is expected and is evidence of architecture-robustness only, never of
validity; low agreement is evidence that the optimization may be exploiting
PeptideBERT-specific structure and is reported as a limitation (AUDIT 60.2,
pre-registered before any result was computed).

MahLooL (the solubility model) is reported to outperform the state of the art
ON SHORT PEPTIDES, but its labels still come from PROSO II. It is a model that
generalizes better to short sequences, not a model trained on short-sequence
labels. That distinction is not blurred here.

STATISTIC: Spearman rank correlation against the in-loop scores, per property.
NO comparison at 0.5. The two models are calibrated differently, so a naive
threshold comparison measures calibration rather than agreement. Where a
feasibility-style comparison is wanted, the held-out threshold that reproduces
the in-loop prevalence on the same set is used, and that is stated as what was
done.

Provenance (recorded on the spot, AUDIT 60.5 -- this closes a known release
blocker, it is not routine bookkeeping):
  repo    https://github.com/ur-whitelab/peptide-dashboard
  commit  passed in as --commit and verified against the checkout
  DOI     10.1021/acs.jcim.2c01317
  licence GPL-3.0 (upstream LICENSE), which is NOT compatible with vendoring
          into an MIT-licensed repository -- the weights are REFERENCED here
          and never copied in.

Preprocessing is taken from the upstream inference path
(src/components/lib/tf-models.js), not guessed:
  stoi    A1 R2 N3 D4 C5 Q6 E7 G8 H9 I10 L11 K12 M13 F14 P15 S16 T17 W18 Y19 V20
  input 1 the integer-encoded sequence, unpadded
  input 2 bincount over 21 bins, bin 0 (pad) dropped, divided by its sum
          -> a 20-dim amino-acid frequency vector

Model -> property mapping, from each model's own card.json:
  hemo-rnn   "Hemolytic Prediction"   -> hemolysis   (same direction as in-loop)
  human-rnn  "Nonfouling Prediction"  -> nonfouling  (same direction as in-loop)
  sol-rnn    "Solubility Prediction"  -> solubility  (same direction as in-loop)

Usage (run from the repository root; the checkout is passed as a path and no
interpreter is run from inside it):
  python c3_heldout_dashboard_v1.py --dashboard <checkout> --commit <sha>
      --starts ... --arms ... --enumeration ... [--json out.json] [--csv out.csv]
"""

import argparse
import collections
import csv
import json
import os
import statistics
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np  # noqa: E402

TERMINOLOGY = ("independence check / proxy-robustness analysis; "
               "NOT an external validation metric (AUDIT 60.1)")
DOI = "10.1021/acs.jcim.2c01317"
REPO = "https://github.com/ur-whitelab/peptide-dashboard"

STOI = {"A": 1, "R": 2, "N": 3, "D": 4, "C": 5, "Q": 6, "E": 7, "G": 8,
        "H": 9, "I": 10, "L": 11, "K": 12, "M": 13, "F": 14, "P": 15,
        "S": 16, "T": 17, "W": 18, "Y": 19, "V": 20}
MODELS = {"hemolysis": "hemo-rnn", "nonfouling": "human-rnn", "solubility": "sol-rnn"}


def encode(seq):
    seq = seq.strip().upper()
    toks = [STOI[c] for c in seq]
    counts = np.bincount(np.array(toks, dtype=np.int32), minlength=21)[1:]
    freq = counts / counts.sum()
    return toks, freq


def spearman(x, y):
    from scipy.stats import spearmanr
    s = spearmanr(x, y)
    return float(s.statistic), float(s.pvalue)


def load_models(dash):
    import tf_keras
    out = {}
    for prop, name in MODELS.items():
        p = os.path.join(dash, "models", name, "keras_model")
        with open(os.path.join(p, "model.json"), "r", encoding="utf-8") as fh:
            arch = fh.read()
        m = tf_keras.models.model_from_json(arch)
        m.load_weights(os.path.join(p, "model_weights.h5"))
        out[prop] = m
    return out


def score(models, seqs, batch=512):
    """Score every sequence under all three models, batching by length so no
    padding is introduced (the upstream inference path pads nothing)."""
    preds = {p: np.zeros(len(seqs)) for p in models}
    by_len = collections.defaultdict(list)
    for i, s in enumerate(seqs):
        by_len[len(s)].append(i)
    for L, idx in sorted(by_len.items()):
        for k in range(0, len(idx), batch):
            chunk = idx[k:k + batch]
            toks = np.zeros((len(chunk), L), dtype=np.int32)
            freqs = np.zeros((len(chunk), 20), dtype=np.float32)
            for j, i in enumerate(chunk):
                t, f = encode(seqs[i])
                toks[j] = t
                freqs[j] = f
            for prop, m in models.items():
                y = m.predict([toks, freqs], verbose=0)
                preds[prop][chunk] = np.asarray(y).reshape(-1)
    return preds


def collect(starts_path, arms_path, enum_path):
    """Every sequence this leg scores, with its in-loop scores attached."""
    rows = []
    seen = set()

    with open(arms_path, "r", encoding="utf-8") as fh:
        arms = list(csv.DictReader(fh))

    # the 73 starts: in-loop scores are identical across arms, take one copy
    with open(starts_path, "r", encoding="utf-8") as fh:
        ids = {s["seq_id"] for s in json.load(fh)["starts"]}
    for r in arms:
        key = ("starts", r["seq_id"])
        if r["seq_id"] in ids and key not in seen:
            seen.add(key)
            rows.append({"group": "starts", "arm": "-", "run": "-",
                         "seq_id": r["seq_id"],
                         "sequence": r["start_seq"].strip().upper(),
                         "inloop_solubility": float(r["start_sol"]),
                         "inloop_nonfouling": float(r["start_nf"]),
                         "inloop_hemolysis": float(r["start_hem"])})
    # terminal sequences of all arms
    for r in arms:
        rows.append({"group": "terminal", "arm": r["arm"], "run": r["run"],
                     "seq_id": r["seq_id"],
                     "sequence": r["final_seq"].strip().upper(),
                     "inloop_solubility": float(r["final_sol"]),
                     "inloop_nonfouling": float(r["final_nf"]),
                     "inloop_hemolysis": float(r["final_hem"])})
    # feasible subset of the union enumeration
    with open(enum_path, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["stored_feasible"] not in ("True", "true", "1"):
                continue
            rows.append({"group": "enumeration_feasible", "arm": "-",
                         "run": r["space"], "seq_id": r["seq_id"],
                         "sequence": r["candidate"].strip().upper(),
                         "inloop_solubility": float(r["sol"]),
                         "inloop_nonfouling": float(r["nf"]),
                         "inloop_hemolysis": float(r["hem"])})
    return rows


def prevalence_matched_threshold(held, inloop, inloop_thr, higher_is_better=True):
    """The held-out threshold that reproduces the in-loop PREVALENCE on this
    same set. Used instead of comparing both models at 0.5."""
    if higher_is_better:
        k = sum(1 for v in inloop if v >= inloop_thr)
    else:
        k = sum(1 for v in inloop if v <= inloop_thr)
    n = len(held)
    if k == 0 or k == n:
        return None, k / n
    s = sorted(held, reverse=higher_is_better)
    return float(s[k - 1]), k / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dashboard", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--enumeration", required=True)
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    head = subprocess.run(["git", "-C", args.dashboard, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    if head != args.commit:
        sys.exit("checkout HEAD %s does not match --commit %s" % (head, args.commit))

    print("=" * 84)
    print("C3  HELD-OUT LEG A: peptide-dashboard, all three properties")
    print("=" * 84)
    print(TERMINOLOGY)
    print("repo   %s" % REPO)
    print("commit %s" % head)
    print("DOI    %s" % DOI)
    print("licence GPL-3.0 upstream; weights REFERENCED, never vendored")
    print()
    print("This leg buys MODEL-FAMILY independence, NOT data independence: these models")
    print("are trained on the same datasets as the in-loop predictor and are among")
    print("PeptideBERT's own baselines. High agreement is architecture-robustness only.")
    print()

    rows = collect(args.starts, args.arms, args.enumeration)
    seqs = [r["sequence"] for r in rows]
    print("sequences scored: %d  (starts %d, terminal %d, enumeration feasible %d)"
          % (len(rows),
             sum(1 for r in rows if r["group"] == "starts"),
             sum(1 for r in rows if r["group"] == "terminal"),
             sum(1 for r in rows if r["group"] == "enumeration_feasible")))
    print("distinct sequences: %d" % len({s for s in seqs}))

    models = load_models(args.dashboard)
    preds = score(models, seqs)
    for prop in MODELS:
        for i, r in enumerate(rows):
            r["heldout_" + prop] = float(preds[prop][i])

    # ---- Spearman, per property, per group and pooled
    print("\n" + "-" * 84)
    print("SPEARMAN RANK CORRELATION, HELD-OUT vs IN-LOOP, PER PROPERTY")
    print("-" * 84)
    print("no threshold comparison at 0.5: the two models are calibrated differently")
    print()
    groups = [("ALL POOLED", rows)]
    for g in ("starts", "terminal", "enumeration_feasible"):
        groups.append((g, [r for r in rows if r["group"] == g]))
    for arm in sorted({r["arm"] for r in rows if r["group"] == "terminal"}):
        groups.append(("terminal:" + arm,
                       [r for r in rows if r["group"] == "terminal" and r["arm"] == arm]))
    # Per-seed, i.e. per run. The seed is a replicate, so the spread across these
    # says whether the pooled agreement is stable or carried by one run.
    for run in sorted({r["run"] for r in rows if r["group"] == "terminal"}):
        groups.append(("  seed:" + run,
                       [r for r in rows if r["group"] == "terminal" and r["run"] == run]))

    results = {}
    print("%-28s %6s %22s %22s %22s"
          % ("group", "n", "nonfouling (KEY)", "hemolysis", "solubility"))
    for name, g in groups:
        if len(g) < 3:
            continue
        cell = {}
        for prop in ("nonfouling", "hemolysis", "solubility"):
            rho, p = spearman([r["inloop_" + prop] for r in g],
                              [r["heldout_" + prop] for r in g])
            cell[prop] = {"rho": rho, "p": p, "n": len(g)}
        results[name] = cell
        print("%-28s %6d   rho %+.4f p %-7.1g   rho %+.4f p %-7.1g   rho %+.4f p %-7.1g"
              % (name, len(g),
                 cell["nonfouling"]["rho"], cell["nonfouling"]["p"],
                 cell["hemolysis"]["rho"], cell["hemolysis"]["p"],
                 cell["solubility"]["rho"], cell["solubility"]["p"]))

    print()
    print("NONFOULING IS THE COLUMN THAT MATTERS: it is the binding constraint.")
    k = results["ALL POOLED"]["nonfouling"]
    print("  pooled nonfouling Spearman = %+.4f (p = %.3g, n = %d)"
          % (k["rho"], k["p"], k["n"]))

    # ---- prevalence-matched threshold, stated as such, instead of 0.5
    print("\n" + "-" * 84)
    print("FEASIBILITY-STYLE COMPARISON, PREVALENCE-MATCHED (NOT a 0.5 comparison)")
    print("-" * 84)
    pooled = rows
    prev = {}
    for prop, thr, hib in (("nonfouling", 0.5, True), ("solubility", 0.5, True),
                           ("hemolysis", 0.5, False)):
        t, p = prevalence_matched_threshold(
            [r["heldout_" + prop] for r in pooled],
            [r["inloop_" + prop] for r in pooled], thr, hib)
        prev[prop] = {"inloop_prevalence": p, "matched_heldout_threshold": t,
                      "inloop_threshold": thr, "higher_is_better": hib}
        print("  %-12s in-loop prevalence at %.2f = %.4f  ->  held-out threshold "
              "reproducing it = %s" % (prop, thr, p, ("%.6f" % t) if t is not None else "n/a"))
    print("  This is what was done; the two models were NOT compared at a shared 0.5.")

    if args.out_csv:
        cols = ["group", "arm", "run", "seq_id", "sequence",
                "inloop_solubility", "inloop_nonfouling", "inloop_hemolysis",
                "heldout_solubility", "heldout_nonfouling", "heldout_hemolysis"]
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({c: r[c] for c in cols})
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "terminology": TERMINOLOGY,
                "what_this_leg_buys": "model-family independence, NOT data independence; "
                                      "these models share training data with the in-loop "
                                      "predictor and are among PeptideBERT's own baselines",
                "provenance": {"repo": REPO, "commit": head, "doi": DOI,
                               "licence": "GPL-3.0 upstream; referenced, not vendored"},
                "mahlool_note": "the solubility model is reported to outperform the state of "
                                "the art on short peptides, but its labels still come from "
                                "PROSO II: it generalizes better to short sequences, it is "
                                "not trained on short-sequence labels",
                "model_mapping": MODELS,
                "n_scored": len(rows),
                "spearman": results,
                "prevalence_matched_thresholds": prev,
            }, fh, indent=2)
        print("wrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
