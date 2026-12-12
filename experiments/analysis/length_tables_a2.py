"""A2 length-confound tables: the three groups that had no committed provenance.

Background (AUDIT 48.3, 55.3, 56.5).  The planning document attributed these
three groups of numbers to ``experiments/analysis/length_bias2.py``.  That
attribution is wrong: that script's stdout does not contain them.  They were
recomputed read-only in AUDIT 55.3 from the same pinned inputs and agreed, but
no *committed* script plus committed inputs produced them, so they sat on the
A7 untraceable-number list.  This script is their committed provenance.

``length_bias2.py`` is NOT modified: it holds a byte-for-byte verified baseline
(AUDIT 55.1) and editing it would void that baseline.  The overlapping inputs
and the union construction are rebuilt here independently.

The three groups:
  T1  feasible rate by RESULT length x operation
  T2  mean predictor score by RESULT length (hemolysis, nonfouling, solubility)
  T3  insertion-vs-substitution feasible-rate reversal, controlling for PARENT
      length -- the direct answer to reviewer A2

Conventions
-----------
Pre-registered boundary 0.50 on all three properties, per-property convention.
Thresholds and the feasibility rule are NOT re-implemented here: they come from
``experiments/harness/scoring.py``, which reads the harness config named by
``AGENTP_HARNESS_CONFIG`` and has deliberately no default (CLAUDE.md
constraint 2).  Import fails loudly without that variable, which is correct.

Space (B1 structural warning)
-----------------------------
  SUB    substitution-only       = <neigh_run>/neighbours.jsonl   (8,683 rows)
  INDEL  insertions + deletions  = <agg_run>/edits.jsonl          (10,553 rows)
  VAR    union                   = 19,236 rows, 4,737 feasible

``edits.jsonl`` does NOT restate the substitutions; the aggressive run reuses
them by reference (``substitutions_reused_run``).  Treating ``edits.jsonl`` as
the whole space silently drops 8,683 candidates.  Reference implementation for
the union: ``sweep_thresholds_c3.py``.

Reporting rule (standing rule 5): every documented value is compared against
the recomputation and BOTH values are printed.  The document is not edited and
no recomputed value is adjusted to meet it.

Usage:
  python experiments/analysis/length_tables_a2.py <neigh_run_dir> <agg_run_dir>
         [--json out.json] [--csv out.csv]
"""

import argparse
import csv
import decimal
import json
import os
import sys
from collections import defaultdict

from experiments.harness import scoring

OPS = ("sub", "ins", "del")
OP_FULL = {"substitution": "sub", "insertion": "ins", "deletion": "del"}

EXPECT_SPACE = {
    "sub_rows": 8683,
    "indel_rows": 10553,
    "union_rows": 19236,
    "union_feasible": 4737,
    "n_starts": 73,
}

# ------------------------------------------------------------------ expected
# Values as the planning document writes them, kept as STRINGS so that each
# comparison is made at the document's own precision rather than at ours.

EXPECT_T1 = {
    (4, "sub"): (76, "0.2895"),
    (4, "del"): (179, "0.1285"),
    (5, "sub"): (3800, "0.2424"),
    (5, "ins"): (96, "0.6562"),
    (5, "del"): (26, "0.3077"),
    (6, "sub"): (570, "0.2544"),
    (6, "ins"): (4600, "0.4070"),
    (6, "del"): (51, "0.1961"),
    (7, "sub"): (1064, "0.2754"),
    (7, "ins"): (670, "0.3537"),
    (7, "del"): (71, "0.1408"),
    (8, "sub"): (1520, "0.1618"),
    (8, "ins"): (1224, "0.2770"),
    (8, "del"): (48, "0.0625"),
    (9, "sub"): (1026, "0.0770"),
    (9, "ins"): (1720, "0.1099"),
    (11, "sub"): (627, "0.1595"),
    (12, "ins"): (687, "0.0247"),
}

EXPECT_T2 = {
    3: {"hem": "0.5930", "nf": "0.5646", "sol": "0.9480"},
    5: {"hem": "0.3130", "nf": "0.4138", "sol": "0.8150"},
    7: {"hem": "0.1165", "nf": "0.4247", "sol": "0.7902"},
    9: {"hem": "0.0381", "nf": "0.3193", "sol": "0.7723"},
    12: {"hem": "0.0317", "nf": "0.2915", "sol": "0.9548"},
}

EXPECT_T3 = {
    4: {"ins": "0.656", "sub": "0.290"},
    5: {"ins": "0.407", "sub": "0.242"},
    7: {"ins": "0.277", "sub": "0.275"},
    8: {"ins": "0.110", "sub": "0.162"},
    11: {"ins": "0.025", "sub": "0.160"},
}

# The document's own claim about where the reversal happens.
EXPECT_CROSSING = "parent length 7 to 8"


# ------------------------------------------------------------------ helpers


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


def agrees(doc_str, value):
    """Does ``value`` round to the document's string at the document's precision?

    Returns "agree", "double_rounded" or "disagree".  "double_rounded" means the
    document's string is not a correct rounding of the recomputed value, but IS
    a correct rounding of that value already rounded to four places, i.e. the
    document rounded a rounded number.  It is reported as its own category
    rather than folded into either of the other two: the underlying value is
    the same, but the printed digit is not one this data produces.

    The document does not state a tie-breaking rule, and two of its values sit
    exactly on a half, so both half-up and half-even are accepted at each
    precision.  A tie-break difference is not a numerical discrepancy and is
    not reported as one.
    """
    places = len(doc_str.split(".")[1]) if "." in doc_str else 0
    if doc_str in _round(value, places):
        return "agree"
    if places < 4 and any(
        doc_str in _round(decimal.Decimal(four), places) for four in _round(value, 4)
    ):
        return "double_rounded"
    return "disagree"


def _round(value, places):
    """Both tie-breakings of ``value`` at ``places`` decimals, as strings.

    Decimal rather than ``%f`` so that a value sitting exactly on a half is
    resolved by a stated rule rather than by the binary representation.
    """
    if not isinstance(value, decimal.Decimal):
        value = decimal.Decimal(repr(float(value)))
    q = decimal.Decimal(1).scaleb(-places)
    return {
        str(value.quantize(q, rounding=rule))
        for rule in (decimal.ROUND_HALF_UP, decimal.ROUND_HALF_EVEN)
    }


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def load_union(neigh_dir, agg_dir):
    """Build the VAR union, one dict per candidate.  Keeps parent and result
    length separately: T1/T2 key on the result length, T3 on the parent."""
    rows = []

    for d in read_jsonl(os.path.join(neigh_dir, "neighbours.jsonl")):
        rows.append(
            {
                "seq_id": d["seq_id"],
                "start_seq": d["start_seq"],
                "cand": d["neighbour"],
                "op": "sub",
                "len_parent": len(d["start_seq"]),
                "len_result": len(d["neighbour"]),
                "sol": float(d["solubility"]),
                "nf": float(d["nonfouling"]),
                "hem": float(d["hemolysis"]),
                "stored_feasible": bool(d["feasible"]),
            }
        )

    indel_types = defaultdict(int)
    for d in read_jsonl(os.path.join(agg_dir, "edits.jsonl")):
        indel_types[d.get("edit_type")] += 1
        rows.append(
            {
                "seq_id": d["seq_id"],
                "start_seq": d["start_seq"],
                "cand": d["candidate"],
                "op": OP_FULL.get(d["edit_type"], d["edit_type"]),
                "len_parent": int(d["length_before"]),
                "len_result": int(d["length_after"]),
                "sol": float(d["solubility"]),
                "nf": float(d["nonfouling"]),
                "hem": float(d["hemolysis"]),
                "stored_feasible": bool(d["feasible"]),
            }
        )

    return rows, dict(indel_types)


# ------------------------------------------------------------------ gates


def verify_gates(neigh_dir, agg_dir, rows, indel_types):
    checks = []

    def ok(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    thr = {"sol": scoring.SOL_MIN, "nf": scoring.NF_MIN, "hem": scoring.HEM_MAX}
    ok(
        "boundary is the pre-registered 0.50 on all three properties",
        thr == {"sol": 0.5, "nf": 0.5, "hem": 0.5},
        thr,
    )
    ok(
        "thresholds taken from scoring.py under AGENTP_HARNESS_CONFIG",
        bool(os.environ.get("AGENTP_HARNESS_CONFIG")),
        os.environ.get("AGENTP_HARNESS_CONFIG"),
    )
    ok(
        "hemolysis scale / predictor as released",
        (scoring.HEMOLYSIS_SCALE, scoring.PREDICTOR) == ("prob", "released"),
        {"scale": scoring.HEMOLYSIS_SCALE, "predictor": scoring.PREDICTOR},
    )

    n_sub = sum(1 for r in rows if r["op"] == "sub")
    n_indel = len(rows) - n_sub
    ok("substitution rows == 8,683", n_sub == EXPECT_SPACE["sub_rows"], n_sub)
    ok("edits.jsonl rows == 10,553", n_indel == EXPECT_SPACE["indel_rows"], n_indel)
    ok(
        "union == 8,683 + 10,553 == 19,236 (B1: edits.jsonl is NOT the whole space)",
        len(rows) == EXPECT_SPACE["union_rows"],
        {"sub": n_sub, "indel": n_indel, "union": len(rows)},
    )
    ok(
        "edits.jsonl holds only insertion/deletion rows, so the union double-counts nothing",
        set(indel_types) == {"insertion", "deletion"},
        indel_types,
    )

    starts = {r["seq_id"] for r in rows}
    ok("73 starts", len(starts) == EXPECT_SPACE["n_starts"], len(starts))

    # the manifests must pin the same enumeration the union assumes
    mans = {}
    for tag, d in (("neigh", neigh_dir), ("agg", agg_dir)):
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as fh:
            mans[tag] = json.load(fh)
    ok(
        "aggressive run declares reuse of this substitution enumeration",
        mans["agg"]["config"].get("substitutions_reused_run")
        == os.path.basename(run_tag(neigh_dir)),
        mans["agg"]["config"].get("substitutions_reused_run"),
    )
    ok(
        "both runs pin the same starts file",
        mans["neigh"]["config"]["starts_file_sha256"]
        == mans["agg"]["config"]["starts_file_sha256"],
        mans["neigh"]["config"]["starts_file_sha256"],
    )
    ok(
        "identical predictor checkpoints across both runs",
        mans["neigh"]["config"]["checkpoint_sha256"]
        == mans["agg"]["config"]["checkpoint_sha256"],
        "equal" if mans["neigh"]["config"]["checkpoint_sha256"]
        == mans["agg"]["config"]["checkpoint_sha256"] else "DIFFER",
    )
    llm = {t: m.get("llm_calls") for t, m in mans.items()}
    ok("llm_calls == 0 in both runs", set(llm.values()) == {0}, llm)

    # the rule gate: scoring.py's feasibility must reproduce the stored flag,
    # otherwise every rate below is computed under a different rule than the
    # one the enumeration recorded.
    mism = [
        r
        for r in rows
        if scoring.is_feasible(r["sol"], r["nf"], r["hem"]) != r["stored_feasible"]
    ]
    ok(
        "scoring.is_feasible reproduces the stored feasible flag",
        not mism,
        "%d/%d rows disagree" % (len(mism), len(rows)),
    )
    f_tot = sum(1 for r in rows if r["stored_feasible"])
    ok("union feasible == 4,737", f_tot == EXPECT_SPACE["union_feasible"], f_tot)

    return checks


def run_tag(path):
    return path.rstrip("\\/")


# ------------------------------------------------------------------ tables


def table1(rows):
    """Feasible rate by result length x operation."""
    cells = defaultdict(lambda: {"n": 0, "feasible": 0})
    for r in rows:
        c = cells[(r["len_result"], r["op"])]
        c["n"] += 1
        c["feasible"] += int(r["stored_feasible"])
    out = {}
    for key, c in cells.items():
        out[key] = {"n": c["n"], "feasible": c["feasible"], "rate": c["feasible"] / c["n"]}
    return out


def table2(rows):
    """Mean predictor score by result length."""
    by_len = defaultdict(list)
    for r in rows:
        by_len[r["len_result"]].append(r)
    out = {}
    for ln, grp in by_len.items():
        out[ln] = {
            "n": len(grp),
            "hem": mean(r["hem"] for r in grp),
            "nf": mean(r["nf"] for r in grp),
            "sol": mean(r["sol"] for r in grp),
        }
    return out


def table3(rows):
    """Feasible rate by parent length x operation: the A2 reversal."""
    cells = defaultdict(lambda: defaultdict(lambda: {"n": 0, "feasible": 0}))
    for r in rows:
        c = cells[r["len_parent"]][r["op"]]
        c["n"] += 1
        c["feasible"] += int(r["stored_feasible"])
    out = {}
    for lp, ops in cells.items():
        out[lp] = {
            op: {"n": c["n"], "feasible": c["feasible"], "rate": c["feasible"] / c["n"]}
            for op, c in ops.items()
        }
    return out


def crossings(t3):
    """Every parent length where sign(ins - sub) flips from the previous one.

    Reported as a list rather than a single point: whether the reversal is a
    single crossing is a finding, not an assumption.
    """
    lens = sorted(lp for lp in t3 if "ins" in t3[lp] and "sub" in t3[lp])
    signs = []
    for lp in lens:
        diff = t3[lp]["ins"]["rate"] - t3[lp]["sub"]["rate"]
        signs.append((lp, diff, "ins>sub" if diff > 0 else ("ins<sub" if diff < 0 else "tie")))
    flips = []
    for (lp0, d0, s0), (lp1, d1, s1) in zip(signs, signs[1:]):
        if s0 != s1:
            flips.append({"from_parent": lp0, "to_parent": lp1, "from": s0, "to": s1,
                          "diff_from": d0, "diff_to": d1})
    return signs, flips


# ------------------------------------------------------------------ compare


def compare(t1, t2, t3, t3_flips):
    """Documented value against recomputation, both printed either way."""
    rep = {"agree": [], "double_rounded": [], "disagree": [],
           "in_data_not_in_doc": [], "in_doc_not_in_data": []}

    for key in sorted(EXPECT_T1):
        exp_n, exp_rate = EXPECT_T1[key]
        got = t1.get(key)
        if got is None:
            rep["in_doc_not_in_data"].append(
                {"table": "T1", "key": "len %d %s" % key, "doc": "n=%d rate=%s" % (exp_n, exp_rate),
                 "recomputed": "cell absent from the enumeration"}
            )
            continue
        n_ok = got["n"] == exp_n
        verdict = agrees(exp_rate, got["rate"])
        item = {
            "table": "T1",
            "key": "len %d %s" % key,
            "doc": "n=%d rate=%s" % (exp_n, exp_rate),
            "recomputed": "n=%d rate=%.4f" % (got["n"], got["rate"]),
        }
        rep[verdict if n_ok else "disagree"].append(item)
    for key in sorted(t1):
        if key not in EXPECT_T1:
            rep["in_data_not_in_doc"].append(
                {"table": "T1", "key": "len %d %s" % key,
                 "recomputed": "n=%d rate=%.4f" % (t1[key]["n"], t1[key]["rate"])}
            )

    for ln in sorted(EXPECT_T2):
        got = t2.get(ln)
        if got is None:
            rep["in_doc_not_in_data"].append(
                {"table": "T2", "key": "len %d" % ln, "doc": str(EXPECT_T2[ln]),
                 "recomputed": "length absent from the enumeration"}
            )
            continue
        for prop in ("hem", "nf", "sol"):
            doc = EXPECT_T2[ln][prop]
            item = {
                "table": "T2",
                "key": "len %d %s" % (ln, prop),
                "doc": doc,
                "recomputed": "%.4f" % got[prop],
            }
            rep[agrees(doc, got[prop])].append(item)
    for ln in sorted(t2):
        if ln not in EXPECT_T2:
            rep["in_data_not_in_doc"].append(
                {"table": "T2", "key": "len %d" % ln,
                 "recomputed": "n=%d hem=%.4f nf=%.4f sol=%.4f"
                 % (t2[ln]["n"], t2[ln]["hem"], t2[ln]["nf"], t2[ln]["sol"])}
            )

    for lp in sorted(EXPECT_T3):
        got = t3.get(lp)
        if got is None:
            rep["in_doc_not_in_data"].append(
                {"table": "T3", "key": "parent %d" % lp, "doc": str(EXPECT_T3[lp]),
                 "recomputed": "parent length absent from the enumeration"}
            )
            continue
        for op in ("ins", "sub"):
            doc = EXPECT_T3[lp][op]
            cell = got.get(op)
            if cell is None:
                rep["in_doc_not_in_data"].append(
                    {"table": "T3", "key": "parent %d %s" % (lp, op), "doc": doc,
                     "recomputed": "cell absent"}
                )
                continue
            item = {
                "table": "T3",
                "key": "parent %d %s" % (lp, op),
                "doc": doc,
                "recomputed": "%.4f" % cell["rate"],
            }
            rep[agrees(doc, cell["rate"])].append(item)
    for lp in sorted(t3):
        if lp not in EXPECT_T3:
            rep["in_data_not_in_doc"].append(
                {"table": "T3", "key": "parent %d" % lp,
                 "recomputed": " ".join(
                     "%s=%.4f(n=%d)" % (op, t3[lp][op]["rate"], t3[lp][op]["n"])
                     for op in OPS if op in t3[lp])}
            )

    # the document's crossing-point claim
    single = len(t3_flips) == 1
    doc_flip = [f for f in t3_flips if (f["from_parent"], f["to_parent"]) == (7, 8)]
    rep["crossing"] = {
        "doc": EXPECT_CROSSING,
        "recomputed": "; ".join(
            "%d->%d (%s to %s)" % (f["from_parent"], f["to_parent"], f["from"], f["to"])
            for f in t3_flips
        ) or "no sign change",
        "doc_claim_present": bool(doc_flip),
        "is_the_only_crossing": single,
    }
    return rep


# ------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neigh_dir")
    ap.add_argument("agg_dir")
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    rows, indel_types = load_union(args.neigh_dir, args.agg_dir)

    checks = verify_gates(args.neigh_dir, args.agg_dir, rows, indel_types)
    print("=" * 78)
    print("GATES")
    print("=" * 78)
    for c in checks:
        print("[%s] %s" % ("PASS" if c["pass"] else "FAIL", c["check"]))
        print("        %s" % (c["detail"],))
    failed = [c for c in checks if not c["pass"]]
    print("\n%d/%d checks pass." % (len(checks) - len(failed), len(checks)))
    if failed:
        print("\nABORT: gates failed; no table computed.")
        return 1

    t1 = table1(rows)
    t2 = table2(rows)
    t3 = table3(rows)
    t3_signs, t3_flips = crossings(t3)

    print("\n" + "=" * 78)
    print("T1  feasible rate by RESULT length x operation  (boundary 0.50)")
    print("=" * 78)
    hdr = "%-8s %18s %18s %18s" % ("len_res", "sub n/feas/rate", "ins n/feas/rate", "del n/feas/rate")
    print(hdr)
    print("-" * len(hdr))
    for ln in sorted({k[0] for k in t1}):
        cells = []
        for op in OPS:
            c = t1.get((ln, op))
            cells.append("%6d %5d %.4f" % (c["n"], c["feasible"], c["rate"]) if c else "%18s" % "-")
        print("%-8d %18s %18s %18s" % (ln, cells[0], cells[1], cells[2]))

    print("\n" + "=" * 78)
    print("T2  mean predictor score by RESULT length")
    print("=" * 78)
    hdr = "%-8s %8s %10s %10s %10s" % ("len_res", "n", "hem", "nf", "sol")
    print(hdr)
    print("-" * len(hdr))
    for ln in sorted(t2):
        v = t2[ln]
        print("%-8d %8d %10.4f %10.4f %10.4f" % (ln, v["n"], v["hem"], v["nf"], v["sol"]))

    print("\n" + "=" * 78)
    print("T3  feasible rate by PARENT length: insertion against substitution")
    print("=" * 78)
    print("controls for parent length: insertion and substitution are compared within")
    print("the same parent size, so the comparison is not confounded by length itself")
    hdr = "%-9s %16s %16s %16s %12s %9s" % (
        "parent", "ins n/rate", "sub n/rate", "del n/rate", "ins - sub", "order")
    print(hdr)
    print("-" * len(hdr))
    for lp in sorted(t3):
        cells = []
        for op in OPS:
            c = t3[lp].get(op)
            cells.append("%6d %.4f" % (c["n"], c["rate"]) if c else "%13s" % "-")
        ins = t3[lp].get("ins")
        sub = t3[lp].get("sub")
        if ins and sub:
            diff = ins["rate"] - sub["rate"]
            order = "ins>sub" if diff > 0 else ("ins<sub" if diff < 0 else "tie")
            tail = "%12.4f %9s" % (diff, order)
        else:
            tail = "%12s %9s" % ("-", "-")
        print("%-9d %16s %16s %16s %s" % (lp, cells[1], cells[0], cells[2], tail))

    print("\nsign changes in (insertion rate - substitution rate), by parent length:")
    if t3_flips:
        for f in t3_flips:
            print("  parent %d -> %d : %s -> %s  (%+.4f -> %+.4f)"
                  % (f["from_parent"], f["to_parent"], f["from"], f["to"],
                     f["diff_from"], f["diff_to"]))
    else:
        print("  none")

    rep = compare(t1, t2, t3, t3_flips)

    print("\n" + "=" * 78)
    print("DOCUMENTED VALUE AGAINST RECOMPUTATION")
    print("=" * 78)
    print("standing rule 5: both values are reported; the document is not edited.")
    print("\n%d documented values agree." % len(rep["agree"]))
    print("%d documented values disagree." % len(rep["disagree"]))
    for item in rep["disagree"]:
        print("  DISAGREE %s %s: doc %s | recomputed %s"
              % (item["table"], item["key"], item["doc"], item["recomputed"]))
    print("%d documented values are this same number printed from an already-rounded one."
          % len(rep["double_rounded"]))
    for item in rep["double_rounded"]:
        print("  DOUBLE-ROUNDED %s %s: doc %s | recomputed %s"
              % (item["table"], item["key"], item["doc"], item["recomputed"]))
        print("      the document's last digit is a rounding of the 4-place value,"
              " not of this one")

    if rep["in_doc_not_in_data"]:
        print("\ndocumented but absent from the enumeration:")
        for item in rep["in_doc_not_in_data"]:
            print("  %s %s: doc %s | %s"
                  % (item["table"], item["key"], item.get("doc"), item["recomputed"]))
    print("\npresent in the enumeration but NOT listed in the document (%d):"
          % len(rep["in_data_not_in_doc"]))
    for item in rep["in_data_not_in_doc"]:
        print("  %s %s: %s" % (item["table"], item["key"], item["recomputed"]))

    c = rep["crossing"]
    print("\ncrossing point of the T3 reversal:")
    print("  doc:         %s" % c["doc"])
    print("  recomputed:  %s" % c["recomputed"])
    print("  the documented 7->8 crossing is present: %s" % c["doc_claim_present"])
    print("  it is the only sign change:              %s" % c["is_the_only_crossing"])

    if args.out_csv:
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["table", "key_kind", "key", "operation", "n", "feasible",
                        "feasible_rate", "mean_hem", "mean_nf", "mean_sol"])
            for (ln, op) in sorted(t1):
                v = t1[(ln, op)]
                w.writerow(["T1", "len_result", ln, op, v["n"], v["feasible"],
                            "%.6f" % v["rate"], "", "", ""])
            for ln in sorted(t2):
                v = t2[ln]
                w.writerow(["T2", "len_result", ln, "all", v["n"], "", "",
                            "%.6f" % v["hem"], "%.6f" % v["nf"], "%.6f" % v["sol"]])
            for lp in sorted(t3):
                for op in OPS:
                    if op in t3[lp]:
                        v = t3[lp][op]
                        w.writerow(["T3", "len_parent", lp, op, v["n"], v["feasible"],
                                    "%.6f" % v["rate"], "", "", ""])
        print("\nwrote %s" % args.out_csv)

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(
                {
                    "harness_config": os.environ.get("AGENTP_HARNESS_CONFIG"),
                    "thresholds": {
                        "t_sol": scoring.SOL_MIN,
                        "t_nf": scoring.NF_MIN,
                        "t_hem": scoring.HEM_MAX,
                    },
                    "space": {
                        "neigh_run": os.path.basename(run_tag(args.neigh_dir)),
                        "agg_run": os.path.basename(run_tag(args.agg_dir)),
                        "sub_rows": sum(1 for r in rows if r["op"] == "sub"),
                        "indel_rows": sum(1 for r in rows if r["op"] != "sub"),
                        "union_rows": len(rows),
                        "union_feasible": sum(1 for r in rows if r["stored_feasible"]),
                        "indel_types": indel_types,
                    },
                    "gate_checks": checks,
                    "T1_rate_by_result_length_and_operation": {
                        "%d|%s" % k: v for k, v in sorted(t1.items())
                    },
                    "T2_mean_score_by_result_length": {
                        str(k): v for k, v in sorted(t2.items())
                    },
                    "T3_rate_by_parent_length": {
                        str(k): v for k, v in sorted(t3.items())
                    },
                    "T3_ins_minus_sub": [
                        {"len_parent": lp, "diff": d, "order": s} for lp, d, s in t3_signs
                    ],
                    "T3_sign_changes": t3_flips,
                    "comparison_against_document": rep,
                },
                fh,
                indent=2,
            )
        print("\nwrote %s" % args.out_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
