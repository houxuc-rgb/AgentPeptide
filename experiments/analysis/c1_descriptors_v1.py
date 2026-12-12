"""C1: first-principles (non-learned) descriptors.

PART OF AN INDEPENDENCE CHECK / PROXY-ROBUSTNESS ANALYSIS.
This is NOT an external validation metric. These descriptors are computed from
the sequence alone by fixed published scales; they say nothing about whether
any peptide actually has a predicted property. This paper does not validate
design quality and experimental measurement remains owed (#10). See AUDIT 60.

Descriptors and the scales they use, NAMED (an unnamed hydrophobicity scale is
not reproducible):

  length                 number of residues
  net_charge_pH7         Bio.SeqUtils.ProtParam.ProteinAnalysis.charge_at_pH(7.0)
                         (Bjellqvist pKa values as shipped by Biopython)
  gravy_kyte_doolittle   ProteinAnalysis.gravy(scale="KyteDoolitle"),
                         i.e. the Kyte & Doolittle (1982) hydropathy scale,
                         passed explicitly rather than relying on the default
  aromaticity            ProteinAnalysis.aromaticity(), the Lobry & Gautier
                         (1994) relative frequency of F + W + Y
  isoelectric_point      ProteinAnalysis.isoelectric_point()
  polar_fraction         fraction of residues in POLAR_UNCHARGED (named below)
  charged_fraction       fraction of residues in CHARGED (named below)
  polar_or_charged_frac  fraction in POLAR_UNCHARGED | CHARGED

Residue-set conventions are written out here rather than assumed, because
"polar fraction" has no single standard definition:

  CHARGED          = D E K R H   (H included; it is only partially protonated
                                  at pH 7, so CHARGED_STRICT without H is also
                                  reported)
  CHARGED_STRICT   = D E K R
  POLAR_UNCHARGED  = S T N Q C Y

Library and version are recorded in the output (C0 / AUDIT 60.5 obliges this
for every external tool used in Part C).

Usage:
  python c1_descriptors_v1.py --starts data/starts_v1_73.json
      --arms results/derived/margin_arms_v1.csv
      --enumeration results/derived/margin_v1_enumerations.csv
      [--json out.json] [--csv out.csv]
"""

import argparse
import collections
import csv
import importlib.metadata as md
import json
import statistics
import sys

from Bio.SeqUtils.ProtParam import ProteinAnalysis

CHARGED = set("DEKRH")
CHARGED_STRICT = set("DEKR")
POLAR_UNCHARGED = set("STNQCY")

# Kyte & Doolittle (1982) hydropathy, written out so the per-residue
# correlation in this file does not depend on an import for its scale.
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2}
# Formal side-chain charge at pH 7, the second axis C1 asks the per-residue
# feasible-fraction ranking to be correlated against.
FORMAL_CHARGE = {aa: 0.0 for aa in KD}
FORMAL_CHARGE.update({"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1})

TERMINOLOGY = ("independence check / proxy-robustness analysis; "
               "NOT an external validation metric (AUDIT 60.1)")


def descriptors(seq):
    seq = seq.strip().upper()
    pa = ProteinAnalysis(seq)
    n = len(seq)
    return {
        "sequence": seq,
        "length": n,
        "net_charge_pH7": pa.charge_at_pH(7.0),
        "gravy_kyte_doolittle": pa.gravy(scale="KyteDoolitle"),
        "aromaticity": pa.aromaticity(),
        "isoelectric_point": pa.isoelectric_point(),
        "polar_fraction": sum(1 for c in seq if c in POLAR_UNCHARGED) / n,
        "charged_fraction": sum(1 for c in seq if c in CHARGED) / n,
        "charged_fraction_strict": sum(1 for c in seq if c in CHARGED_STRICT) / n,
        "polar_or_charged_fraction": sum(1 for c in seq if c in POLAR_UNCHARGED | CHARGED) / n,
        "wlf_fraction": sum(1 for c in seq if c in set("WLF")) / n,
    }


FIELDS = ["length", "net_charge_pH7", "gravy_kyte_doolittle", "aromaticity",
          "isoelectric_point", "polar_fraction", "charged_fraction",
          "charged_fraction_strict", "polar_or_charged_fraction", "wlf_fraction"]


def summarize(rows):
    out = {"n": len(rows)}
    for f in FIELDS:
        v = [r[f] for r in rows]
        out[f] = {"mean": statistics.mean(v), "median": statistics.median(v),
                  "sd": statistics.stdev(v) if len(v) > 1 else 0.0,
                  "min": min(v), "max": max(v)}
    return out


def spearman(x, y):
    """Spearman rho with average ranks for ties, plus scipy's value when
    available so the hand computation is checked rather than trusted."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = rank(x), rank(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    rho = num / den if den else float("nan")
    try:
        from scipy.stats import spearmanr
        s = spearmanr(x, y)
        return rho, float(s.statistic), float(s.pvalue)
    except Exception:
        return rho, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--enumeration", required=True)
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    print("=" * 80)
    print("C1  FIRST-PRINCIPLES DESCRIPTORS (non-learned)")
    print("=" * 80)
    print(TERMINOLOGY)
    print("library: biopython %s   GRAVY scale: Kyte-Doolittle (passed explicitly)"
          % md.version("biopython"))
    print("aromaticity: Lobry & Gautier relative frequency of F+W+Y")
    print("net charge: charge_at_pH(7.0), Bjellqvist pKa as shipped by Biopython")
    print("CHARGED = DEKRH   CHARGED_STRICT = DEKR   POLAR_UNCHARGED = STNQCY")
    print()

    # ---- the 73 starts
    with open(args.starts, "r", encoding="utf-8") as fh:
        starts_doc = json.load(fh)
    starts = {s["seq_id"]: s["sequence"].strip().upper() for s in starts_doc["starts"]}
    rows = []
    for sid, seq in sorted(starts.items()):
        d = descriptors(seq)
        d.update({"group": "starts", "arm": "-", "run": "-", "seq_id": sid})
        rows.append(d)

    # ---- terminal sequences per arm, and the paired start->terminal direction
    per_arm_pairs = collections.defaultdict(list)
    with open(args.arms, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            dt = descriptors(r["final_seq"])
            dt.update({"group": "terminal", "arm": r["arm"], "run": r["run"],
                       "seq_id": r["seq_id"]})
            rows.append(dt)
            per_arm_pairs[r["arm"]].append((descriptors(r["start_seq"]), dt))

    # ---- feasible subset of the union enumeration
    n_enum = 0
    enum_rows = []
    with open(args.enumeration, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n_enum += 1
            if r["stored_feasible"] in ("True", "true", "1"):
                d = descriptors(r["candidate"])
                d.update({"group": "enumeration_feasible", "arm": "-",
                          "run": r["space"], "seq_id": r["seq_id"]})
                enum_rows.append(d)
    rows.extend(enum_rows)
    print("groups: starts %d | terminal %d | enumeration feasible %d of %d rows"
          % (len(starts), sum(1 for r in rows if r["group"] == "terminal"),
             len(enum_rows), n_enum))

    # ---- summaries
    summaries = {}
    print("\n" + "-" * 80)
    print("GROUP SUMMARIES (mean)")
    print("-" * 80)
    hdr = "%-26s %5s " % ("group", "n") + " ".join("%>9s" % "" for _ in ())
    print("%-26s %5s %7s %8s %8s %7s %7s %7s %7s"
          % ("group", "n", "length", "charge", "gravy", "arom", "pI", "polar", "charged"))
    groups = [("starts", [r for r in rows if r["group"] == "starts"])]
    for arm in sorted({r["arm"] for r in rows if r["group"] == "terminal"}):
        groups.append(("terminal:" + arm,
                       [r for r in rows if r["group"] == "terminal" and r["arm"] == arm]))
    groups.append(("enumeration_feasible", enum_rows))
    for name, g in groups:
        if not g:
            continue
        s = summarize(g)
        summaries[name] = s
        print("%-26s %5d %7.3f %8.3f %8.3f %7.3f %7.2f %7.3f %7.3f"
              % (name, s["n"], s["length"]["mean"], s["net_charge_pH7"]["mean"],
                 s["gravy_kyte_doolittle"]["mean"], s["aromaticity"]["mean"],
                 s["isoelectric_point"]["mean"], s["polar_fraction"]["mean"],
                 s["charged_fraction"]["mean"]))

    # ---- direction of change start -> terminal, per arm (paired)
    print("\n" + "-" * 80)
    print("DIRECTION OF CHANGE, START -> TERMINAL, PER ARM (paired, mean delta)")
    print("-" * 80)
    print("prediction under test (mechanism result): controllers remove W/L/F and insert")
    print("polar and charged residues, so GRAVY and W/L/F should fall while polar and")
    print("charged fractions rise. Pre-registered expectation: drift toward polar-rich")
    print("composition (AUDIT 60.6); reported plainly, not as a surprise.")
    print()
    print("%-20s %6s %9s %9s %9s %9s %9s %9s"
          % ("arm", "n", "d_gravy", "d_wlf", "d_polar", "d_charged", "d_charge", "d_arom"))
    directions = {}
    for arm, pairs in sorted(per_arm_pairs.items()):
        d = {}
        for f in FIELDS:
            deltas = [t[f] - s[f] for s, t in pairs]
            d[f] = {"mean": statistics.mean(deltas),
                    "median": statistics.median(deltas),
                    "n_up": sum(1 for x in deltas if x > 0),
                    "n_down": sum(1 for x in deltas if x < 0),
                    "n_flat": sum(1 for x in deltas if x == 0)}
        directions[arm] = d
        print("%-20s %6d %+9.4f %+9.4f %+9.4f %+9.4f %+9.4f %+9.4f"
              % (arm, len(pairs), d["gravy_kyte_doolittle"]["mean"], d["wlf_fraction"]["mean"],
                 d["polar_fraction"]["mean"], d["charged_fraction"]["mean"],
                 d["net_charge_pH7"]["mean"], d["aromaticity"]["mean"]))
    print()
    for arm, d in sorted(directions.items()):
        g, w = d["gravy_kyte_doolittle"], d["wlf_fraction"]
        print("  %-20s GRAVY down in %d of %d, W/L/F down in %d of %d, polar up in %d of %d"
              % (arm, g["n_down"], g["n_down"] + g["n_up"] + g["n_flat"],
                 w["n_down"], w["n_down"] + w["n_up"] + w["n_flat"],
                 d["polar_fraction"]["n_up"],
                 d["polar_fraction"]["n_up"] + d["polar_fraction"]["n_down"]
                 + d["polar_fraction"]["n_flat"]))

    # ---- the owed formal correlation: per-residue feasible fraction vs scales
    print("\n" + "-" * 80)
    print("PER-RESIDUE FEASIBLE-FRACTION RANKING vs NAMED SCALES (the owed correlation)")
    print("-" * 80)
    frac = collections.defaultdict(lambda: [0, 0])
    with open(args.enumeration, "r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["space"] != "sub" or not r["to"]:
                continue
            frac[r["to"]][1] += 1
            if r["stored_feasible"] in ("True", "true", "1"):
                frac[r["to"]][0] += 1
    res = sorted(frac)
    ff = [frac[a][0] / frac[a][1] for a in res]
    kd = [KD[a] for a in res]
    ch = [FORMAL_CHARGE[a] for a in res]
    print("n residues = %d (substitution space, introduced residue)" % len(res))
    for label, axis in (("Kyte-Doolittle hydropathy", kd), ("formal charge at pH 7", ch)):
        rho, srho, p = spearman(ff, axis)
        chk = "" if srho is None else "   (scipy %.4f, p = %.3g)" % (srho, p)
        print("  Spearman(feasible fraction, %-26s) = %+.4f%s" % (label, rho, chk))
    print()
    print("  %-4s %8s %10s %8s" % ("aa", "feas_frac", "KD", "charge"))
    for a in sorted(res, key=lambda x: -frac[x][0] / frac[x][1]):
        print("  %-4s %8.4f %10.1f %8.1f" % (a, frac[a][0] / frac[a][1], KD[a], FORMAL_CHARGE[a]))

    if args.out_csv:
        cols = ["group", "arm", "run", "seq_id", "sequence"] + FIELDS
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in cols})
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "terminology": TERMINOLOGY,
                "library": {"biopython": md.version("biopython")},
                "scales": {"gravy": "Kyte-Doolittle (1982), passed explicitly",
                           "aromaticity": "Lobry & Gautier (1994), F+W+Y relative frequency",
                           "net_charge": "charge_at_pH(7.0), Bjellqvist pKa via Biopython",
                           "CHARGED": sorted(CHARGED),
                           "CHARGED_STRICT": sorted(CHARGED_STRICT),
                           "POLAR_UNCHARGED": sorted(POLAR_UNCHARGED)},
                "group_summaries": summaries,
                "direction_of_change_per_arm": directions,
                "per_residue_correlation": {
                    "n_residues": len(res),
                    "residues": res,
                    "feasible_fraction": {a: frac[a][0] / frac[a][1] for a in res},
                    "spearman_vs_kyte_doolittle": spearman(ff, kd)[0],
                    "spearman_vs_formal_charge": spearman(ff, ch)[0],
                },
            }, fh, indent=2)
        print("wrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
