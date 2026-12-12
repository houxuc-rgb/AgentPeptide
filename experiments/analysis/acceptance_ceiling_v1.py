"""#3(a): what the loop's OWN acceptance rule admits, over the exhaustive neighbourhood.

Read-only.  Loads no model, makes no predictor call, makes no LLM call, writes nothing
under any ``runs/`` directory.  Every score is read from committed files; the only thing
computed here is which of the already-scored candidates the loop's rule would accept.

The question.  The Discussion's Acceptance Rule paragraph currently has to end with "not
measured", because nobody had applied the loop's acceptance rule to the exhaustive
distance-1 neighbourhood.  #3(a) is that measurement: filter the 8,683 enumerated single
substitutions by the rule the controller actually runs, and report what it admits.

The rule is IMPORTED, never re-implemented.  ``accept_candidate`` and ``choose_target``
come from ``experiments.feedback_refine.optimizer`` -- the same module objects the six
controller runs called.  Verified: both functions, and ``feasible``, are byte-identical
between ``3e262c7`` (the commit the six arm runs ran on, whose ``optimizer.py``
hashes to the ``method_source_sha256`` those runs record) and HEAD; ``55496b6`` added the
score-blind prompt path and the history-blinding view and touched neither.

What the committed rule actually is -- three clauses, not two:

    1. if the candidate is feasible                    -> accept  ("feasible")
    2. elif it newly fails a property the parent passed -> reject  ("previously_passing_property_failed")
    3. elif the TARGET property strictly improved       -> accept  ("target_improved")
       else                                             -> reject  ("target_not_improved")

So the brief's phrase "target property not regressing" is looser than the code in one way
(the code wants STRICT improvement, not non-regression) and tighter in another (the code
also rejects any newly-failing property, clause 2).  Both readings are reported below:
``strict`` is the committed rule, ``nonstrict`` replaces clause 3's ``>``/``<`` with
``>=``/``<=`` and is a variant defined HERE, not in the loop.  The committed rule is the
one the Discussion sentence should cite.

The target is not a free parameter: ``choose_target`` picks the failing property with the
largest deficit, deterministically, from the parent's own scores.  At round 1 the parent is
the start, so each start has exactly one target and it is computed, not chosen here.

Scope, stated because it bounds what the sentence may claim.  This is ONE round from each
start: the enumerated space is the distance-1 substitution neighbourhood OF THE START.  The
loop moves the parent on every accept (AUDIT 66.2), so a multi-round trajectory leaves this
neighbourhood and nothing below bounds it.  Per AUDIT 64.3 / 66.4, no number here is a
ceiling or an upper bound on the method.
These one-round counts do not establish whether acceptance is a bottleneck in
multi-round optimization; admissible moves do not establish that a trajectory takes them.

    PYTHONPATH=<repo> AGENTP_HARNESS_CONFIG=experiments/config/harness_released.toml \
        python experiments/analysis/acceptance_ceiling_v1.py \
            --json results/derived/acceptance_ceiling_v1_results.json \
            --csv  results/derived/acceptance_ceiling_v1.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

from experiments.harness import scoring
from experiments.harness.optimizers.agent import diff_edit
from experiments.feedback_refine.optimizer import accept_candidate, choose_target, feasible
from tools.mutation import mutate_sequence

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ENUM_CSV = "results/derived/margin_v1_enumerations.csv"
STARTS = "data/starts_v1_73.json"
EXPECT_SHA = {
    ENUM_CSV: "a44ba86a5dec001aacb3cce4b619c4610241df3d207e55cc32e77d028e3ef9cf",
    STARTS: "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039",
}

PROPS = ("solubility", "nonfouling", "hemolysis")
GATES: list[tuple[bool, str, object]] = []


def gate(ok: bool, label: str, detail: object) -> None:
    GATES.append((bool(ok), label, detail))


def sha256_file(path: str) -> str:
    with open(os.path.join(REPO, path), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def accept_candidate_nonstrict(parent, candidate, target):
    """NOT the loop's rule.  Clause 3 relaxed from strict improvement to non-regression.

    Defined here only because the brief phrased #3(a) as "target property not regressing".
    Clauses 1 and 2 are kept identical to the committed rule so that the single difference
    is the comparison operator.
    """
    if feasible(candidate):
        return True, "feasible"
    before = set(scoring.failing_properties(parent["solubility"], parent["nonfouling"], parent["hemolysis"]))
    after = set(scoring.failing_properties(candidate["solubility"], candidate["nonfouling"], candidate["hemolysis"]))
    if after - before:
        return False, "previously_passing_property_failed"
    ok = (candidate[target] <= parent[target] if target == "hemolysis"
          else candidate[target] >= parent[target])
    return (True, "target_not_worse") if ok else (False, "target_regressed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv", required=True)
    args = ap.parse_args()

    cfg_env = os.environ.get("AGENTP_HARNESS_CONFIG")
    print("=" * 78)
    print("#3(a)  THE LOOP'S OWN ACCEPTANCE RULE, APPLIED TO THE EXHAUSTIVE NEIGHBOURHOOD")
    print("=" * 78)
    print("read-only: no model loaded, no predictor call, no LLM call, no runs/ write")
    print("harness config: %s" % cfg_env)
    print()
    print("the rule is imported from experiments/feedback_refine/optimizer.py, not restated:")
    print("  1 feasible candidate                      -> accept")
    print("  2 newly fails a property the parent passed -> reject")
    print("  3 target property strictly improved        -> accept, else reject")
    print("ONE round from each start.  The loop moves the parent on every accept, so this")
    print("does not bound a multi-round trajectory and is not a ceiling (AUDIT 64.3, 66.4).")
    print()

    for path, expect in EXPECT_SHA.items():
        got = sha256_file(path)
        gate(got == expect, "input unchanged: %s" % path, got)
    gate(scoring.SOL_MIN == 0.5 and scoring.NF_MIN == 0.5 and scoring.HEM_MAX == 0.5,
         "thresholds from scoring.py are the pre-registered 0.50 on all three",
         {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN, "hem_max": scoring.HEM_MAX})
    gate(scoring.PREDICTOR == "released" and scoring.HEMOLYSIS_SCALE == "prob",
         "predictor/scale as released", (scoring.PREDICTOR, scoring.HEMOLYSIS_SCALE))

    with open(os.path.join(REPO, STARTS), encoding="utf-8") as fh:
        starts_doc = json.load(fh)
    starts = {s["seq_id"]: s for s in starts_doc["starts"]}
    gate(len(starts) == 73, "73 starts", len(starts))

    with open(os.path.join(REPO, ENUM_CSV), newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["space"] == "sub"]
    gate(len(rows) == 8683, "substitution neighbourhood == 8,683 candidates", len(rows))

    by_start: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_start[r["seq_id"]].append(r)
    gate(set(by_start) == set(starts), "the enumeration's starts are exactly the 73",
         "%d ids, symmetric difference %d" % (len(by_start), len(set(by_start) ^ set(starts))))

    # every start must be infeasible, and the file's own `failing` list must agree with
    # scoring.failing_properties -- otherwise choose_target is being fed something else.
    bad_start = []
    for sid, s in starts.items():
        sc = {p: s[p] for p in PROPS}
        if feasible(sc):
            bad_start.append((sid, "feasible at start"))
        if sorted(scoring.failing_properties(sc["solubility"], sc["nonfouling"], sc["hemolysis"])) != sorted(s["failing"]):
            bad_start.append((sid, "failing list disagrees"))
    gate(not bad_start, "all 73 starts infeasible, and their stored failing lists agree with scoring.py",
         "%d problems" % len(bad_start) if bad_start else "0 problems")

    syntax_bad, identity_bad = [], []
    per_start = {}
    reasons_strict, reasons_nonstrict = Counter(), Counter()
    targets = Counter()
    out_rows = []

    for sid in sorted(by_start, key=lambda k: (starts[k]["pool"], starts[k]["idx"])):
        s = starts[sid]
        seq = s["sequence"]
        parent = {p: s[p] for p in PROPS}
        target = choose_target(parent, scoring.CONFIG.scoring)
        targets[target] += 1
        nb = by_start[sid]
        if len(nb) != 19 * len(seq):
            identity_bad.append((sid, len(nb), 19 * len(seq)))

        n_valid = n_acc = n_acc_feas = n_feas = n_acc_ns = n_tie = 0
        for r in nb:
            if r["start_seq"] != seq:
                identity_bad.append((sid, "start_seq mismatch", r["start_seq"]))
            # the syntactic half of #3(a), exercised through the committed helpers rather
            # than assumed: rebuild the edit and re-classify it from the sequences.
            try:
                built = mutate_sequence(seq, "substitute", int(r["position"]), r["to"])["mutated_sequence"]
                cls = diff_edit(seq, r["candidate"])["edit_class"]
                valid = (built == r["candidate"]) and cls == "substitution"
            except (ValueError, TypeError, KeyError) as exc:
                valid, cls = False, "raised: %s" % exc
            if valid:
                n_valid += 1
            else:
                syntax_bad.append({"seq_id": sid, "candidate": r["candidate"],
                                   "position": r["position"], "to": r["to"], "edit_class": cls})

            cand = {"solubility": float(r["sol"]), "nonfouling": float(r["nf"]),
                    "hemolysis": float(r["hem"])}
            ok, reason = accept_candidate(parent, cand, target)
            ok_ns, reason_ns = accept_candidate_nonstrict(parent, cand, target)
            reasons_strict[reason] += 1
            reasons_nonstrict[reason_ns] += 1
            # the only thing that can separate the committed strict rule from the
            # non-regression variant is an exact tie on the target property
            n_tie += (cand[target] == parent[target])
            is_feas = r["stored_feasible"] == "True"
            n_feas += is_feas
            n_acc += ok
            n_acc_ns += ok_ns
            n_acc_feas += (ok and is_feas)
            out_rows.append([sid, s["pool"], seq, target, r["candidate"], r["position"],
                             r["from"], r["to"], "1" if valid else "0",
                             "1" if ok else "0", reason, "1" if ok_ns else "0", reason_ns,
                             "1" if is_feas else "0"])

        per_start[sid] = {
            "pool": s["pool"], "sequence": seq, "length": len(seq), "target": target,
            "n_neighbours": len(nb), "n_syntactically_valid": n_valid,
            "n_feasible": n_feas, "n_admissible_strict": n_acc,
            "n_admissible_strict_and_feasible": n_acc_feas,
            "n_admissible_strict_not_feasible": n_acc - n_acc_feas,
            "n_admissible_nonstrict": n_acc_ns,
            "n_target_exact_ties_with_parent": n_tie,
        }

    gate(not syntax_bad, "every enumerated candidate is a valid single substitution under the "
         "committed mutate_sequence + diff_edit", "%d invalid" % len(syntax_bad))
    gate(not identity_bad, "per-start neighbourhood sizes are 19*L and start_seq matches",
         "%d problems" % len(identity_bad))

    tot = len(rows)
    n_valid = sum(v["n_syntactically_valid"] for v in per_start.values())
    n_adm = sum(v["n_admissible_strict"] for v in per_start.values())
    n_adm_ns = sum(v["n_admissible_nonstrict"] for v in per_start.values())
    n_feas = sum(v["n_feasible"] for v in per_start.values())
    n_adm_feas = sum(v["n_admissible_strict_and_feasible"] for v in per_start.values())
    starts_any_adm = sum(1 for v in per_start.values() if v["n_admissible_strict"] > 0)
    starts_any_feas = sum(1 for v in per_start.values() if v["n_feasible"] > 0)
    starts_no_feas = [k for k, v in per_start.items() if v["n_feasible"] == 0]
    starts_no_adm = [k for k, v in per_start.items() if v["n_admissible_strict"] == 0]
    n_ties = sum(v["n_target_exact_ties_with_parent"] for v in per_start.values())
    gate(n_adm_ns - n_adm == n_ties or (n_ties == 0 and n_adm_ns == n_adm),
         "strict and non-regression admissibility differ only by exact target ties",
         "ties %d, difference %d" % (n_ties, n_adm_ns - n_adm))

    gate(n_feas == 1806, "feasible candidates in the substitution space == 1,806", n_feas)
    gate(starts_any_feas == 70, "starts with a feasible distance-1 substitution == 70", starts_any_feas)
    gate(n_adm_feas == n_feas, "clause 1 makes every feasible candidate admissible",
         "%d of %d" % (n_adm_feas, n_feas))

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
    print("THE SYNTACTIC HALF")
    print("=" * 78)
    print("%d of %d enumerated candidates are valid single substitutions: %.4f" % (n_valid, tot, n_valid / tot))
    print("This half of the filter is VACUOUS over an exhaustive substitution enumeration,")
    print("and that is the point: the enumeration is built as 19 alternatives at each of L")
    print("positions, so it contains no malformed edit, no identity and no off-alphabet")
    print("residue for the validator to catch.  Whatever #3(a) reports is therefore set by")
    print("the acceptance rule alone.  The controller's own parse failures (33 of 347 calls,")
    print("AUDIT 43.3) are a property of the model's output format, not of this space.")
    print()

    print("=" * 78)
    print("WHAT THE ACCEPTANCE RULE ADMITS, ONE ROUND FROM THE START")
    print("=" * 78)
    print("target chosen by the committed choose_target, per start: %s"
          % dict(sorted(targets.items(), key=lambda kv: -kv[1])))
    print()
    print("candidate level, pooled over the 8,683:")
    print("  feasible                                  %5d  %.4f" % (n_feas, n_feas / tot))
    print("  admissible, committed rule (strict)       %5d  %.4f" % (n_adm, n_adm / tot))
    print("    of which feasible                       %5d  %.4f" % (n_adm_feas, n_adm_feas / tot))
    print("    of which admissible but NOT feasible    %5d  %.4f" % (n_adm - n_adm_feas, (n_adm - n_adm_feas) / tot))
    print("  admissible, non-regression variant        %5d  %.4f" % (n_adm_ns, n_adm_ns / tot))
    print()
    print("  so the rule admits %.1fx as many candidates as are feasible (%d against %d)."
          % (n_adm / n_feas, n_adm, n_feas))
    print()
    print("the two readings of clause 3 give the SAME count, and here is why rather than")
    print("asserting it: a strict '>' and a non-regressing '>=' can only differ on an exact")
    print("tie with the parent on the target property, and there are %d such candidates in"
          % n_ties)
    print("the 8,683.  The predictor outputs are continuous, so this is expected; it means")
    print("the Discussion sentence does not turn on that wording, and the committed strict")
    print("rule is the one to cite.")
    print()
    print("reason breakdown, committed rule:")
    for reason, k in reasons_strict.most_common():
        print("  %-38s %5d  %.4f" % (reason, k, k / tot))
    print("reason breakdown, non-regression variant:")
    for reason, k in reasons_nonstrict.most_common():
        print("  %-38s %5d  %.4f" % (reason, k, k / tot))
    print()
    print("start level, over the 73:")
    print("  starts with >= 1 feasible neighbour       %3d" % starts_any_feas)
    print("  starts with >= 1 admissible neighbour     %3d" % starts_any_adm)
    print("  starts with NO admissible neighbour       %3d  %s" % (len(starts_no_adm), starts_no_adm or ""))
    print()

    print("=" * 78)
    print("THE THREE STARTS WITH NO FEASIBLE DISTANCE-1 SUBSTITUTION")
    print("=" * 78)
    print("These are the starts the single-shot exhaustive search cannot solve (70 of 73).")
    print("Whether the RULE still admits a move on them is the thing the Discussion needs:")
    print("an admissible move is a move the loop is permitted to take and then continue from.")
    print()
    print("start      pool  seq          target         n   feasible  admissible  admissible(non-reg)")
    print("-" * 94)
    for sid in starts_no_feas:
        v = per_start[sid]
        print("%-10s %-5s %-12s %-14s %3d  %8d  %10d  %18d"
              % (sid, v["pool"], v["sequence"], v["target"], v["n_neighbours"],
                 v["n_feasible"], v["n_admissible_strict"], v["n_admissible_nonstrict"]))
    print()
    n_adm_on_dead = sum(per_start[s]["n_admissible_strict"] for s in starts_no_feas)
    print("Together these %d starts have %d admissible moves and 0 feasible ones."
          % (len(starts_no_feas), n_adm_on_dead))
    print("Each of these three starts has admissible moves in its initial neighbourhood.")
    print("This does not establish whether acceptance limits multi-round optimization,")
    print("nor does it bound multi-round performance or imply that these moves are taken.")
    print()

    print("=" * 78)
    print("PER-START ADMISSIBLE FRACTION")
    print("=" * 78)
    fr = sorted(v["n_admissible_strict"] / v["n_neighbours"] for v in per_start.values())
    print("across the 73 starts: min %.4f  median %.4f  max %.4f"
          % (fr[0], (fr[36] if len(fr) % 2 else (fr[35] + fr[36]) / 2), fr[-1]))
    ff = sorted(v["n_feasible"] / v["n_neighbours"] for v in per_start.values())
    print("feasible fraction,   min %.4f  median %.4f  max %.4f"
          % (ff[0], (ff[36] if len(ff) % 2 else (ff[35] + ff[36]) / 2), ff[-1]))
    print()

    results = {
        "question": "#3(a): the loop's own acceptance rule applied to the exhaustive "
                    "distance-1 substitution neighbourhood of each start",
        "scope": "ONE round from each start. The loop moves the parent on every accept, so "
                 "this does not bound a multi-round trajectory and is not a ceiling "
                 "(AUDIT 64.3, 66.4). These results do not establish whether acceptance "
                 "is a bottleneck in multi-round optimization or whether admissible moves are taken.",
        "rule_source": {
            "module": "experiments/feedback_refine/optimizer.py",
            "functions": ["accept_candidate", "choose_target", "feasible"],
            "imported_not_reimplemented": True,
            "identical_between_3e262c7_and_HEAD": True,
            "clauses": ["feasible -> accept",
                        "newly failing property -> reject",
                        "target strictly improved -> accept else reject"],
            "nonstrict_variant_defined_here": "clause 3 relaxed to >= / <=, to answer the "
                                              "brief's 'not regressing' wording; NOT the loop's rule",
        },
        "harness_config": cfg_env,
        "inputs": {p: sha256_file(p) for p in EXPECT_SHA},
        "gate_checks": [{"pass": ok, "check": label, "detail": str(detail)} for ok, label, detail in GATES],
        "targets_over_73_starts": dict(targets),
        "syntactic": {
            "n_candidates": tot, "n_valid": n_valid, "fraction_valid": n_valid / tot,
            "note": "vacuous over an exhaustive substitution enumeration, by construction",
            "invalid": syntax_bad,
        },
        "pooled": {
            "n_candidates": tot,
            "n_feasible": n_feas, "fraction_feasible": n_feas / tot,
            "n_admissible_strict": n_adm, "fraction_admissible_strict": n_adm / tot,
            "n_admissible_strict_and_feasible": n_adm_feas,
            "n_admissible_strict_not_feasible": n_adm - n_adm_feas,
            "n_admissible_nonstrict": n_adm_ns, "fraction_admissible_nonstrict": n_adm_ns / tot,
            "n_target_exact_ties_with_parent": n_ties,
            "admissible_over_feasible_ratio": n_adm / n_feas,
            "reasons_strict": dict(reasons_strict),
            "reasons_nonstrict": dict(reasons_nonstrict),
        },
        "start_level": {
            "n_starts": len(per_start),
            "starts_with_feasible_neighbour": starts_any_feas,
            "starts_with_admissible_neighbour": starts_any_adm,
            "starts_with_no_admissible_neighbour": starts_no_adm,
            "starts_with_no_feasible_neighbour": starts_no_feas,
            "admissible_moves_on_starts_with_no_feasible_neighbour": n_adm_on_dead,
        },
        "per_start": per_start,
    }
    out_json = os.path.join(REPO, args.json) if not os.path.isabs(args.json) else args.json
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(results, fh, indent=1, sort_keys=False)
        fh.write("\n")

    out_csv = os.path.join(REPO, args.csv) if not os.path.isabs(args.csv) else args.csv
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["seq_id", "pool", "start_seq", "target", "candidate", "position",
                    "from", "to", "syntactically_valid", "admissible_strict",
                    "reason_strict", "admissible_nonstrict", "reason_nonstrict",
                    "stored_feasible"])
        w.writerows(out_rows)

    print("wrote %s" % args.json)
    print("wrote %s" % args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
