"""
#9 replacement threshold sweeps (C3): three one-dimensional sweeps over the
property boundaries, on already-enumerated spaces. Predictor-only: no model is
loaded, no LLM is called, nothing is written back into experiments/runs.

Feasibility gate (harness units, hemolysis as probability):
    solubility >= t_sol  AND  nonfouling >= t_nf  AND  hemolysis <= t_hem

Why three 1-D sweeps and not one scalar: moving a single shared t relaxes the
hemolysis bound while tightening solubility and nonfouling simultaneously, so
the resulting curve is non-monotone and is not a threshold sensitivity.

Spaces:
  SUB  substitution-only space        = neighbours.jsonl
  VAR  variable-length single-edit    = neighbours.jsonl (substitutions)
                                      + edits.jsonl (insertions + deletions)
  edits.jsonl deliberately does NOT restate substitutions; the aggressive run
  reuses them by reference, so VAR must be built as the union of both files.

Usage:
  python -I sweep_thresholds_c3.py <neigh_run_dir> <agg_run_dir> <starts_json> [--json out.json]
"""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict

PROPS = ("sol", "nf", "hem")
BASE = {"sol": 0.5, "nf": 0.5, "hem": 0.5}
GRID = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CAP = 5

EXPECT = {
    "starts_sha256": "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039",
    "n_starts": 73,
    "sub_candidates": 8683,
    "sub_feasible_at_half": 1806,
    "var_candidates": 19236,
    "var_feasible_at_half": 4737,
}

# ---------------------------------------------------------------- loading


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def triples(rows):
    """seq_id -> list of (sol, nf, hem); plus the stored feasible flag."""
    by_start = defaultdict(list)
    stored = defaultdict(list)
    for r in rows:
        key = r["seq_id"]
        by_start[key].append((r["solubility"], r["nonfouling"], r["hemolysis"]))
        stored[key].append(bool(r["feasible"]))
    return by_start, stored


def feasible(t, sol, nf, hem):
    return sol >= t["sol"] and nf >= t["nf"] and hem <= t["hem"]


# ---------------------------------------------------------------- gates


def verify_gates(neigh_dir, agg_dir, starts_path, sub, agg, sub_stored, agg_stored):
    """Re-verify both inputs before any sweep number is computed."""
    checks = []

    def ok(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    # 1. starts file identity
    got = sha256_file(starts_path)
    ok(
        "starts_file sha256 == a96fb02e...4039",
        got == EXPECT["starts_sha256"],
        got,
    )

    # 2. both manifests pin that same starts file, the same checkpoints, and no LLM
    mans = {}
    for tag, d in (("neigh", neigh_dir), ("agg", agg_dir)):
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as fh:
            mans[tag] = json.load(fh)
    s_sha = {t: m["config"]["starts_file_sha256"] for t, m in mans.items()}
    ok(
        "both manifests pin the same starts_file_sha256",
        len(set(s_sha.values())) == 1 and s_sha["neigh"] == EXPECT["starts_sha256"],
        s_sha,
    )
    ck = {t: m["config"]["checkpoint_sha256"] for t, m in mans.items()}
    ok(
        "identical predictor checkpoints across both runs",
        ck["neigh"] == ck["agg"],
        "9/9 sha256 equal" if ck["neigh"] == ck["agg"] else ck,
    )
    mv = {t: m.get("model_versions") for t, m in mans.items()}
    ok("identical model_versions", mv["neigh"] == mv["agg"], mv["neigh"])
    # recorded under config in the neighbourhood run, under extra in the
    # aggressive run; accept either rather than assume one layout
    hs = {
        t: (
            m.get("config", {}).get("hemolysis_scale")
            or m.get("extra", {}).get("hemolysis_scale")
        )
        for t, m in mans.items()
    }
    ok(
        "hemolysis on the same scale in both runs",
        hs["neigh"] == hs["agg"] == "prob",
        hs,
    )
    llm = {t: m.get("llm_calls") for t, m in mans.items()}
    ok("llm_calls == 0 in both runs", set(llm.values()) == {0}, llm)
    thr = mans["neigh"]["config"]["thresholds_harness_units"]
    ok(
        "enumeration ran at the pre-registered 0.5/0.5/0.5",
        thr == {"sol_min": 0.5, "nf_min": 0.5, "hem_max": 0.5},
        thr,
    )
    ok(
        "aggressive run declares reuse of this substitution enumeration",
        mans["agg"]["config"].get("substitutions_reused_run")
        == os.path.basename(neigh_dir.rstrip("\\/")),
        mans["agg"]["config"].get("substitutions_reused_run"),
    )

    # 3. candidate counts
    n_sub = sum(len(v) for v in sub.values())
    n_agg = sum(len(v) for v in agg.values())
    ok("substitution candidates == 8,683", n_sub == EXPECT["sub_candidates"], n_sub)
    ok(
        "substitution + insertion/deletion == 19,236",
        n_sub + n_agg == EXPECT["var_candidates"],
        {"sub": n_sub, "indel": n_agg, "union": n_sub + n_agg},
    )

    # 4. the indel file really holds no substitutions (so the union double-counts nothing)
    types = defaultdict(int)
    for r in read_jsonl(os.path.join(agg_dir, "edits.jsonl")):
        types[r.get("edit_type")] += 1
    ok(
        "edits.jsonl holds only insertion/deletion rows",
        set(types) == {"insertion", "deletion"},
        dict(types),
    )

    # 5. same 73 starts, same set, in both spaces
    ok(
        "73 starts in the substitution space",
        len(sub) == EXPECT["n_starts"],
        len(sub),
    )
    ok(
        "identical start set in both spaces",
        set(sub) == set(agg),
        "%d shared" % len(set(sub) & set(agg)),
    )

    # 6. THE re-thresholding gate: recomputing the gate from the stored raw
    #    scores at 0.5/0.5/0.5 must reproduce the stored feasible flag exactly.
    #    If this fails, re-thresholding these files is not valid.
    mism = 0
    tot = 0
    for store, space in ((sub_stored, sub), (agg_stored, agg)):
        for key, scores in space.items():
            for (sol, nf, hem), flag in zip(scores, store[key]):
                tot += 1
                if feasible(BASE, sol, nf, hem) != flag:
                    mism += 1
    ok(
        "recomputed gate reproduces stored feasible flag (re-thresholding valid)",
        mism == 0,
        "%d/%d rows disagree" % (mism, tot),
    )

    # 7. feasible counts at 0.5 reproduce the headline numbers
    f_sub = sum(
        1 for v in sub.values() for s in v if feasible(BASE, *s)
    )
    f_var = f_sub + sum(
        1 for v in agg.values() for s in v if feasible(BASE, *s)
    )
    ok(
        "substitution feasible at 0.5 == 1,806",
        f_sub == EXPECT["sub_feasible_at_half"],
        f_sub,
    )
    ok(
        "variable-length feasible at 0.5 == 4,737",
        f_var == EXPECT["var_feasible_at_half"],
        f_var,
    )

    return checks


# ---------------------------------------------------------------- sweeps


def binding(t, scores):
    """For a start with no feasible candidate: which single constraint, if
    dropped, would make it non-empty. Returns a sorted tuple; empty tuple means
    no single relaxation suffices (two or more bind jointly)."""
    out = []
    for drop in PROPS:
        relaxed = dict(t)
        relaxed[drop] = 0.0 if drop == "sol" or drop == "nf" else 1.0
        if any(feasible(relaxed, *s) for s in scores):
            out.append(drop)
    return tuple(sorted(out))


def grid_point(t, sub, agg, starts):
    n_sub = f_sub = n_var = f_var = 0
    per_sub = []
    per_var = []
    sub_empty = []
    both_empty = 0
    rescued = 0

    for key in starts:
        s_scores = sub[key]
        v_scores = s_scores + agg[key]
        s_f = sum(1 for s in s_scores if feasible(t, *s))
        v_f = sum(1 for s in v_scores if feasible(t, *s))
        n_sub += len(s_scores)
        f_sub += s_f
        n_var += len(v_scores)
        f_var += v_f
        per_sub.append(s_f / len(s_scores))
        per_var.append(v_f / len(v_scores))
        if s_f == 0:
            sub_empty.append(key)
            if v_f > 0:
                rescued += 1
            else:
                both_empty += 1

    n = len(starts)
    # Predicted random-arm count at cap 5, per start then summed. Pooled p is
    # NOT used: it would wash out the across-start spread that decides whether
    # a random draw finds anything.
    rand_sub = sum(1.0 - (1.0 - p) ** CAP for p in per_sub)
    rand_var = sum(1.0 - (1.0 - p) ** CAP for p in per_var)

    binds = defaultdict(int)
    for key in sub_empty:
        binds[binding(t, sub[key])] += 1

    return {
        "thresholds": dict(t),
        "sub_pooled_rate": f_sub / n_sub,
        "sub_per_start_mean": sum(per_sub) / n,
        "var_pooled_rate": f_var / n_var,
        "var_per_start_mean": sum(per_var) / n,
        "sub_feasible": f_sub,
        "var_feasible": f_var,
        "N_sub_empty": len(sub_empty),
        "N_rescued": rescued,
        "N_both_empty": both_empty,
        "ceiling_d1_sub": n - len(sub_empty),
        "ceiling_d1_var": n - both_empty,
        "rand5_sub": rand_sub,
        "rand5_var": rand_var,
        "binds": {("+".join(k) if k else "needs>=2"): v for k, v in sorted(binds.items())},
    }


def informative(pt, n=73):
    """C3's own criterion: the distance-1 ceiling is below n (so a 73/73 result
    is not pre-ordained) AND the predicted random count sits well below that
    ceiling (so the comparison has headroom). 'Well below' is taken as a margin
    of at least 5 starts, i.e. the random arm cannot reach the ceiling by luck."""
    ceil = pt["ceiling_d1_sub"]
    return ceil < n and (ceil - pt["rand5_sub"]) >= 5.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("neigh_dir")
    ap.add_argument("agg_dir")
    ap.add_argument("starts")
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    sub_rows = read_jsonl(os.path.join(args.neigh_dir, "neighbours.jsonl"))
    agg_rows = read_jsonl(os.path.join(args.agg_dir, "edits.jsonl"))
    sub, sub_stored = triples(sub_rows)
    agg, agg_stored = triples(agg_rows)
    for key in sub:
        agg.setdefault(key, [])

    checks = verify_gates(
        args.neigh_dir, args.agg_dir, args.starts, sub, agg, sub_stored, agg_stored
    )

    print("=" * 78)
    print("GATE RE-VERIFICATION")
    print("=" * 78)
    for c in checks:
        print("[%s] %s" % ("PASS" if c["pass"] else "FAIL", c["check"]))
        print("        %s" % (c["detail"],))
    failed = [c for c in checks if not c["pass"]]
    print("\n%d/%d checks pass." % (len(checks) - len(failed), len(checks)))
    if failed:
        print("\nABORT: gate re-verification failed; no sweep numbers computed.")
        return 1

    starts = sorted(sub)
    sweeps = {
        # (property moved, grid ordered loosest -> tightest, what tightening means)
        "H": ("hem", list(reversed(GRID)), "tightening hemolysis = LOWERING t_hem"),
        "N": ("nf", list(GRID), "tightening nonfouling = RAISING t_nf"),
        "S": ("sol", list(GRID), "tightening solubility = RAISING t_sol"),
    }

    results = {}
    for name, (prop, order, direction) in sweeps.items():
        pts = []
        for val in order:
            t = dict(BASE)
            t[prop] = val
            pt = grid_point(t, sub, agg, starts)
            pt["moved"] = prop
            pt["value"] = val
            pt["informative"] = informative(pt, len(starts))
            pts.append(pt)
        results[name] = {"property": prop, "direction": direction, "points": pts}

        label = {"hem": "t_hem", "nf": "t_nf", "sol": "t_sol"}[prop]
        print("\n" + "=" * 78)
        print("SWEEP %s - %s moves, other two held at 0.5" % (name, label))
        print("axis runs LOOSEST -> TIGHTEST downward; %s" % direction)
        print("=" * 78)
        hdr = (
            "%-7s %9s %9s %9s %9s %6s %6s %6s %7s %8s %5s"
            % (
                label,
                "poolSUB",
                "meanSUB",
                "poolVAR",
                "meanVAR",
                "subE",
                "resc",
                "bothE",
                "ceilD1",
                "rand@5",
                "info",
            )
        )
        print(hdr)
        print("-" * len(hdr))
        for pt in pts:
            print(
                "%-7.2f %9.4f %9.4f %9.4f %9.4f %6d %6d %6d %7d %8.2f %5s"
                % (
                    pt["value"],
                    pt["sub_pooled_rate"],
                    pt["sub_per_start_mean"],
                    pt["var_pooled_rate"],
                    pt["var_per_start_mean"],
                    pt["N_sub_empty"],
                    pt["N_rescued"],
                    pt["N_both_empty"],
                    pt["ceiling_d1_sub"],
                    pt["rand5_sub"],
                    "yes" if pt["informative"] else "no",
                )
            )
        print("\nbinding property among the substitution-empty starts")
        print("(which single constraint, dropped alone, would make the start non-empty)")
        for pt in pts:
            if pt["N_sub_empty"]:
                print("  %s=%.2f  n=%-3d %s" % (label, pt["value"], pt["N_sub_empty"], pt["binds"]))
            else:
                print("  %s=%.2f  n=0" % (label, pt["value"]))

    print("\n" + "=" * 78)
    print("C3: INFORMATIVE RANGE PER PROPERTY")
    print("=" * 78)
    print("criterion: ceiling_d1 < 73 and (ceiling_d1 - rand@5) >= 5")
    for name in ("H", "N", "S"):
        r = results[name]
        label = {"hem": "t_hem", "nf": "t_nf", "sol": "t_sol"}[r["property"]]
        good = [p["value"] for p in r["points"] if p["informative"]]
        print(
            "\n%s: %s"
            % (label, ("informative at " + ", ".join("%.2f" % v for v in sorted(good))) if good else "NO informative grid point")
        )
        at_half = [p for p in r["points"] if abs(p["value"] - 0.5) < 1e-9][0]
        print(
            "   pre-registered 0.5 -> %s (ceiling %d, rand@5 %.2f, margin %.2f)"
            % (
                "INSIDE" if at_half["informative"] else "OUTSIDE",
                at_half["ceiling_d1_sub"],
                at_half["rand5_sub"],
                at_half["ceiling_d1_sub"] - at_half["rand5_sub"],
            )
        )

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "gate_checks": checks,
                    "base": BASE,
                    "grid": GRID,
                    "cap": CAP,
                    "n_starts": len(starts),
                    "sweeps": results,
                },
                fh,
                indent=2,
            )
        print("\nwrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
