"""C4: held-out leg B -- HemoPI2, hemolysis only, DATA-INDEPENDENT label source.

PART OF AN INDEPENDENCE CHECK / PROXY-ROBUSTNESS ANALYSIS.
NOT an external validation metric. See AUDIT 60.

WHY THIS LEG IS WORTH MORE THAN ITS ACCURACY: HemoPI2 is trained on 1,926
peptides with experimentally determined HC50 against mammalian RBCs, so its
LABEL SOURCE is independent of DBAASP / Hemolytik. That makes its agreement
informative in BOTH directions (AUDIT 60.3, pre-registered).

MODEL CHOICE, pre-registered: the Random Forest is the PRIMARY, because it is
the furthest from the in-loop architecture. ESM2-t6 is the SECONDARY and must
be reported with the note that an ESM-based model shares the
protein-language-model family with PeptideBERT and so buys LESS architectural
independence. The two are never presented as equally independent.

STATISTIC: Spearman against the in-loop hemolysis scores on the starts and the
arm endpoints. NO threshold comparison -- HemoPI2's own defaults (0.46 for
RF/Hybrid1, 0.55 for ESM/Hybrid2) are deliberately not used, because comparing
thresholds across differently calibrated models measures calibration rather
than agreement.

Direction check: HemoPI2's "ML Score" / "ESM Score" is p(hemolytic), and the
in-loop hemolysis score is also p(hemolytic), so the two run in the SAME
direction and a positive rho means agreement.

HemoPI2 runs in an ISOLATED virtualenv, never in the project venv: it pins
numpy 1.26.4 / scipy / pandas / scikit-learn 1.3.1, and installing it into the
project environment would downgrade numpy and scipy under every other analysis
in this repository. Nothing is vendored.

Usage (from the repository root):
  python c4_heldout_hemopi2_v1.py --hemopi2-venv <venv> --work <dir>
      --arms results/derived/margin_arms_v1.csv [--json out.json] [--csv out.csv]
"""

import argparse
import csv
import json
import os
import subprocess
import sys

TERMINOLOGY = ("independence check / proxy-robustness analysis; "
               "NOT an external validation metric (AUDIT 60.1)")
PROVENANCE = {
    "repo": "https://github.com/raghavagps/HemoPI2",
    "paper_doi": "10.1038/s42003-025-07615-w",
    "paper": "Rathore et al., Prediction of hemolytic peptides and their "
             "hemolytic concentration. Commun Biol 8, 176 (2025)",
    "zenodo_doi": "10.5281/zenodo.14676712",
    "licence": "GPL-3.0 (LICENSE.txt); referenced, never vendored",
    "label_source": "1,926 peptides with experimentally determined HC50 against "
                    "mammalian RBCs; independent of DBAASP/Hemolytik",
}
MODELS = {"RF": ("1", "ML Score", "primary: furthest from the in-loop architecture"),
          "ESM2-t6": ("3", "ESM Score",
                      "secondary: shares the protein-language-model family with "
                      "PeptideBERT, so buys LESS architectural independence")}


def collect(arms_path):
    """The 73 starts and every arm endpoint, with in-loop hemolysis attached."""
    rows = []
    with open(arms_path, "r", encoding="utf-8") as fh:
        arms = list(csv.DictReader(fh))
    seen = set()
    for r in arms:
        if r["seq_id"] not in seen:
            seen.add(r["seq_id"])
            rows.append({"group": "starts", "arm": "-", "seq_id": r["seq_id"],
                         "sequence": r["start_seq"].strip().upper(),
                         "inloop_hemolysis": float(r["start_hem"])})
    for r in arms:
        rows.append({"group": "terminal", "arm": r["arm"], "seq_id": r["seq_id"],
                     "sequence": r["final_seq"].strip().upper(),
                     "inloop_hemolysis": float(r["final_hem"])})
    return rows


def run_hemopi2(venv, work, seqs, model_flag, tag):
    """Score distinct sequences with one HemoPI2 model, in its own venv."""
    os.makedirs(work, exist_ok=True)
    ordered = sorted(seqs)
    ids = {}
    fasta = os.path.join(work, "in_%s.fasta" % tag)
    with open(fasta, "w", encoding="utf-8", newline="\n") as fh:
        for i, s in enumerate(ordered):
            name = "q%d" % i
            ids[name] = s
            fh.write(">%s\n%s\n" % (name, s))
    out_name = "out_%s.csv" % tag
    exe = os.path.join(venv, "Scripts", "hemopi2_classification.exe")
    env = dict(os.environ)
    env["PATH"] = os.path.join(venv, "Scripts") + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([exe, "-i", os.path.basename(fasta), "-o", out_name,
                           "-m", model_flag, "-wd", "."],
                          cwd=work, capture_output=True, text=True, env=env)
    path = os.path.join(work, out_name)
    if not os.path.exists(path):
        sys.stderr.write(proc.stdout[-3000:] + "\n" + proc.stderr[-3000:] + "\n")
        sys.exit("HemoPI2 (%s) produced no output" % tag)
    scores = {}
    with open(path, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            col = [c for c in r if "Score" in c][0]
            scores[r["Sequence"].strip().upper()] = float(r[col])
    return scores, len(ordered)


def spearman(x, y):
    from scipy.stats import spearmanr
    s = spearmanr(x, y)
    return float(s.statistic), float(s.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hemopi2-venv", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--versions", default="",
                    help="comma-separated pkg==ver list recorded in the output")
    ap.add_argument("--commit", default="")
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    print("=" * 84)
    print("C4  HELD-OUT LEG B: HemoPI2, hemolysis only, data-independent labels")
    print("=" * 84)
    print(TERMINOLOGY)
    for k in ("repo", "paper_doi", "zenodo_doi", "licence", "label_source"):
        print("%-12s %s" % (k, PROVENANCE[k]))
    if args.commit:
        print("%-12s %s" % ("commit", args.commit))
    if args.versions:
        print("%-12s %s" % ("versions", args.versions))
    print()
    print("The label source is what makes this leg worth more than its accuracy.")
    print("RF is PRIMARY; ESM2-t6 is SECONDARY and buys less architectural independence.")
    print()

    rows = collect(args.arms)
    seqs = {r["sequence"] for r in rows}
    print("rows: %d (starts %d, terminal %d); distinct sequences scored: %d"
          % (len(rows), sum(1 for r in rows if r["group"] == "starts"),
             sum(1 for r in rows if r["group"] == "terminal"), len(seqs)))

    results = {}
    for tag, (flag, _col, role) in MODELS.items():
        print("\nrunning HemoPI2 model %s (%s) ..." % (flag, tag))
        scores, n = run_hemopi2(args.hemopi2_venv, args.work, seqs, flag, tag)
        missing = [s for s in seqs if s not in scores]
        if missing:
            sys.exit("HemoPI2 %s returned no score for %d sequences" % (tag, len(missing)))
        for r in rows:
            r["hemopi2_" + tag] = scores[r["sequence"]]
        print("  scored %d distinct sequences; %d distinct score values (rounding in the "
              "upstream CSV creates ties)" % (n, len({round(v, 6) for v in scores.values()})))
        results[tag] = {"role": role, "n_distinct_scored": n,
                        "n_distinct_values": len({round(v, 6) for v in scores.values()}),
                        "groups": {}}

    print("\n" + "-" * 84)
    print("SPEARMAN vs IN-LOOP HEMOLYSIS (no threshold comparison)")
    print("-" * 84)
    groups = [("ALL POOLED", rows), ("starts", [r for r in rows if r["group"] == "starts"]),
              ("terminal", [r for r in rows if r["group"] == "terminal"])]
    for arm in sorted({r["arm"] for r in rows if r["group"] == "terminal"}):
        groups.append(("terminal:" + arm,
                       [r for r in rows if r["group"] == "terminal" and r["arm"] == arm]))
    print("%-28s %6s %26s %26s" % ("group", "n", "RF (PRIMARY)", "ESM2-t6 (secondary)"))
    for name, g in groups:
        if len(g) < 3:
            continue
        cells = {}
        for tag in MODELS:
            rho, p = spearman([r["inloop_hemolysis"] for r in g],
                              [r["hemopi2_" + tag] for r in g])
            cells[tag] = {"rho": rho, "p": p, "n": len(g)}
            results[tag]["groups"][name] = cells[tag]
        print("%-28s %6d       rho %+.4f p %-8.2g       rho %+.4f p %-8.2g"
              % (name, len(g), cells["RF"]["rho"], cells["RF"]["p"],
                 cells["ESM2-t6"]["rho"], cells["ESM2-t6"]["p"]))

    rf = results["RF"]["groups"]["ALL POOLED"]
    es = results["ESM2-t6"]["groups"]["ALL POOLED"]
    print()
    print("PRIMARY RESULT (RF, pooled): rho = %+.4f, p = %.3g, n = %d"
          % (rf["rho"], rf["p"], rf["n"]))
    print("secondary (ESM2-t6, pooled): rho = %+.4f, p = %.3g, n = %d"
          % (es["rho"], es["p"], es["n"]))
    print("ESM2-t6 shares the protein-language-model family with PeptideBERT; its")
    print("agreement therefore buys less architectural independence than RF's.")

    if args.out_csv:
        cols = ["group", "arm", "seq_id", "sequence", "inloop_hemolysis",
                "hemopi2_RF", "hemopi2_ESM2-t6"]
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({c: r[c] for c in cols})
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"terminology": TERMINOLOGY, "provenance": PROVENANCE,
                       "commit": args.commit, "versions": args.versions,
                       "n_rows": len(rows), "n_distinct_sequences": len(seqs),
                       "results": results}, fh, indent=2)
        print("wrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
