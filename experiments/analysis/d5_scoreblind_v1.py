"""Phase 4 / #4: the scored against score-blind comparison at t_nf = 0.60 (D5).

Read-only over `experiments/feedback_refine/runs/`.  No model is loaded, no LLM is called,
nothing is written back into any run directory.

Thresholds are taken from each run's OWN manifest, not from this shell's environment: the
condition is a property of the run.  `AGENTP_HARNESS_CONFIG` is still required (no default,
CLAUDE.md constraint 2) and the config it names is reported, so a mismatch between the
analysis shell and the runs is visible rather than silent.

The margin is the Part B definition, evaluated at the run's own thresholds:

    m = min( nf - t_nf , sol - t_sol , t_hem - hem )

reported raw, with the three signed distances carried separately.

Two wording constraints, applied throughout the output:
  * a distance-1 "ceiling" bounds SINGLE-SHOT EXHAUSTIVE search only.  This loop moves the
    parent on acceptance and is not bounded by it, so neither word is used unqualified.
  * the hemolysis length effect has no established cause; nothing here attributes it.

The comparator for the random floor is the EMPIRICAL arm (AUDIT 66): the two closed forms
are printed as diagnostics only, never as the baseline.

Usage:
  python experiments/analysis/d5_scoreblind_v1.py [--json out.json] [--csv out.csv]
"""

import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiments.analysis.d4_budget_v1 import per_run as budget_per_run

ROOT = Path(__file__).resolve().parents[2]
FB = ROOT / "experiments" / "feedback_refine" / "runs"

CONTROLLERS = ("luna", "claude")
ARMS = ("scored", "blind")
SEEDS = (0, 1, 2)
CAP = 5

RANDOM_060 = ["rc060_v1_73_s%d" % s for s in range(10)]
# AUDIT 66: the empirical floor is the comparator; the closed forms are diagnostics.
FLOOR_EMPIRICAL_NOTE = "AUDIT 66: empirical random arm, the D5 comparator"
CLOSED_FORMS = {"per_start_closed_form": 29.419527368398544,
                "pooled_p_closed_form": 31.46226491291841}
# Base rates for the single-step comparison at this threshold (planning document D5).
BASE_RATE = {"poolSUB": 0.1066, "meanSUB": 0.1198}


def run_name(controller, arm, seed):
    # The original scored Claude seed 1 stopped without a manifest. Preserve it;
    # the separately recorded full restart is the sole completed run for this cell.
    if (controller, arm, seed) == ("claude", "scored", 1):
        return "fb060_claude_v1_73_s1_retry2"
    mid = "_blind" if arm == "blind" else ""
    return "fb060_%s%s_v1_73_s%d" % (controller, mid, seed)


def read_jsonl(path):
    out = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                sys.exit("%s:%d: bad JSON: %s" % (path, ln, exc))
    return out


def margins(sol, nf, hem, thr):
    d = {"m_nf": float(nf) - thr["nf_min"],
         "m_sol": float(sol) - thr["sol_min"],
         "m_hem": thr["hem_max"] - float(hem)}
    d["m"] = min(d.values())
    return d


def mcnemar(a, b):
    """Exact two-sided McNemar on paired per-peptide booleans, as the headline analysis does."""
    from scipy.stats import binomtest
    keys = sorted(set(a) & set(b))
    n01 = sum(1 for k in keys if not a[k] and b[k])
    n10 = sum(1 for k in keys if a[k] and not b[k])
    if n01 + n10 == 0:
        return {"only_a": n10, "only_b": n01, "p": 1.0, "pairs": len(keys)}
    p = binomtest(n10, n01 + n10, 0.5, alternative="two-sided").pvalue
    return {"only_a": n10, "only_b": n01, "p": float(p), "pairs": len(keys)}


def dist(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {"n": len(xs), "mean": statistics.fmean(xs), "median": statistics.median(xs),
            "sd": statistics.stdev(xs) if len(xs) > 1 else 0.0,
            "min": xs[0], "max": xs[-1]}


def load_run(name):
    d = FB / name
    if not d.exists():
        sys.exit("missing run directory: %s" % d)
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((d / "results.json").read_text(encoding="utf-8"))["rows"]
    cfg = man["config"]
    thr = cfg.get("thresholds") or cfg.get("thresholds_harness_units")

    retries = Counter()
    first_prop = {}
    nonpred_rejects = 0
    pred_rejects = 0
    current = None
    for ev in read_jsonl(d / "agent_events.jsonl"):
        if ev.get("seq_id"):
            current = ev["seq_id"]
        sid = ev.get("seq_id") or current
        if ev.get("event") == "proposal_retry":
            retries[ev.get("reason")] += 1
        elif ev.get("event") == "feedback":
            if sid not in first_prop:
                first_prop[sid] = ev
            if not ev["accepted"]:
                # AUDIT 58.4: a rejection is predictor-derived when the acceptance rule
                # looked at a score.  Both of this rule's reject reasons do, so a
                # structural rejection never reaches `feedback` at all -- it is a retry.
                if ev["reason"] in ("target_not_improved",
                                    "previously_passing_property_failed"):
                    pred_rejects += 1
                else:
                    nonpred_rejects += 1

    budget = budget_per_run(name, CAP)
    per_pep = {}
    for r in rows:
        mar = margins(r["final_scores"]["solubility"], r["final_scores"]["nonfouling"],
                      r["final_scores"]["hemolysis"], thr)
        smar = margins(r["start_scores"]["solubility"], r["start_scores"]["nonfouling"],
                       r["start_scores"]["hemolysis"], thr)
        fp = first_prop.get(r["seq_id"])
        per_pep[r["seq_id"]] = {
            "start_seq": r["start_seq"], "final_seq": r["final_seq"],
            "final_feasible": bool(r["final_feasible"]), "stop_reason": r["stop_reason"],
            "rounds": r["rounds"], "k_i": budget["k_per_peptide"].get(r["seq_id"], 0),
            "start_scores": r["start_scores"], "final_scores": r["final_scores"],
            "start_m": smar["m"], "m": mar["m"],
            "m_nf": mar["m_nf"], "m_sol": mar["m_sol"], "m_hem": mar["m_hem"],
            "first_proposal_feasible": (
                bool(fp["scores"]["solubility"] >= thr["sol_min"]
                     and fp["scores"]["nonfouling"] >= thr["nf_min"]
                     and fp["scores"]["hemolysis"] <= thr["hem_max"]) if fp else None),
        }
    return {
        "run": name, "manifest": man, "thresholds": thr, "rows": rows,
        "per_peptide": per_pep,
        "score_blind": bool(cfg["feedback_policy"].get("score_blind", False)),
        "seed": man["seed"],
        "llm_calls": man.get("llm_calls"),
        "predictor_calls": man.get("predictor_calls"),
        "cache_hits": man.get("cache_hits"),
        "sum_k": budget["sum_k"], "max_k": budget["max_k"],
        "retries": dict(retries),
        "nonpredictor_rejections": nonpred_rejects,
        "predictor_rejections": pred_rejects,
        "model_requested": man.get("model_versions", {}).get("inner_llm_requested"),
        "model_served": man.get("model_versions", {}).get("inner_llm_served"),
        "git_sha": man.get("git_sha"), "git_dirty": man.get("git_dirty"),
        "starts_sha": cfg.get("starts_file_sha256"),
        "harness_sha": cfg.get("harness_config_sha256"),
        "agent_cfg_sha": cfg.get("agent_config_sha256"),
        "method_source_sha256": cfg.get("method_source_sha256"),
        "feasible": sum(1 for r in rows if r["final_feasible"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", dest="out_json")
    ap.add_argument("--csv", dest="out_csv")
    args = ap.parse_args()

    if not os.environ.get("AGENTP_HARNESS_CONFIG"):
        sys.exit("AGENTP_HARNESS_CONFIG must be set (no default; CLAUDE.md constraint 2)")

    print("=" * 78)
    print("#4 SCORE-BLIND ABLATION AT t_nf = 0.60 (D5)")
    print("=" * 78)
    print("Two arms, two controllers, three seeds each: 12 runs.  The arms differ in one")
    print("respect only -- the numeric predictor output is removed from what the controller")
    print("sees.  The acceptance rule, the stopping rule, the target choice, the cap, the")
    print("parser and the retry policy are unchanged and still use the predictor.")
    print("Random floor: the EMPIRICAL arm (AUDIT 66).  The closed forms are diagnostics.")
    print("Any distance-1 rate quoted below bounds single-shot exhaustive search only; this")
    print("loop moves the parent on acceptance and is not bounded by it.")
    print("\nanalysis shell AGENTP_HARNESS_CONFIG = %s" % os.environ["AGENTP_HARNESS_CONFIG"])

    runs = {}
    for c in CONTROLLERS:
        for a in ARMS:
            for s in SEEDS:
                n = run_name(c, a, s)
                runs[(c, a, s)] = load_run(n)

    out = {"runs": {}, "harness_config_of_analysis_shell": os.environ["AGENTP_HARNESS_CONFIG"]}
    for r in runs.values():
        out["runs"][r["run"]] = {k: r[k] for k in (
            "seed", "score_blind", "feasible", "llm_calls", "predictor_calls",
            "cache_hits", "sum_k", "max_k", "starts_sha", "harness_sha",
            "agent_cfg_sha", "method_source_sha256", "model_requested", "model_served")}

    # ---------------------------------------------------------------- provenance gates
    print("\n" + "=" * 78)
    print("PROVENANCE AND SINGLE-DIFFERENCE GATES")
    print("=" * 78)
    checks = []

    def ok(name, passed, detail):
        checks.append({"check": name, "pass": bool(passed), "detail": detail})

    thrs = {json.dumps(r["thresholds"], sort_keys=True) for r in runs.values()}
    ok("all 12 runs at the same thresholds", len(thrs) == 1, list(thrs))
    ok("that threshold is sol 0.5 / nf 0.60 / hem 0.5",
       json.loads(list(thrs)[0]) == {"sol_min": 0.5, "nf_min": 0.6, "hem_max": 0.5},
       list(thrs)[0])
    starts = {r["starts_sha"] for r in runs.values()}
    ok("all 12 runs pin the same starts file (a96fb02e...4039)",
       len(starts) == 1 and list(starts)[0].startswith("a96fb02e"), list(starts))
    expected_ids = {s["seq_id"] for s in json.loads(
        (ROOT / "data" / "starts_v1_73.json").read_text(encoding="utf-8"))["starts"]}
    ok("all runs contain each of the 73 starts exactly once",
       len(expected_ids) == 73 and all(len(r["rows"]) == 73 and
           set(r["per_peptide"]) == expected_ids for r in runs.values()),
       {r["run"]: len(r["rows"]) for r in runs.values()})
    blinds = {(c, a, s): r["score_blind"] for (c, a, s), r in runs.items()}
    ok("score_blind is recorded true for exactly the 6 blind runs",
       all(v == (a == "blind") for (c, a, s), v in blinds.items()),
       {"blind_true": sum(1 for v in blinds.values() if v)})
    ms = {r["method_source_sha256"] for r in runs.values()}
    ok("method_source_sha256 identical across all 12 (one optimizer.py for both arms)",
       len(ms) == 1, list(ms))
    weights = {json.dumps(r["manifest"]["extra"]["checkpoint_sha256"], sort_keys=True)
               for r in runs.values()}
    ok("checkpoint hashes identical across all 12", len(weights) == 1, len(weights))
    ok("served model matches requested model in every run",
       all(r["model_served"] == r["model_requested"] for r in runs.values()),
       {r["run"]: r["model_served"] for r in runs.values()})
    caps = {r["max_k"] for r in runs.values()}
    ok("max k_i <= cap 5 in every run", max(caps) <= CAP, {"max_k_seen": max(caps)})

    # the single-difference verification the headline comparison used
    sd = {}
    for c in CONTROLLERS:
        for s in SEEDS:
            a, b = runs[(c, "scored", s)], runs[(c, "blind", s)]
            keys = sorted(set(a["per_peptide"]) & set(b["per_peptide"]))
            mism = [k for k in keys
                    if a["per_peptide"][k]["start_seq"] != b["per_peptide"][k]["start_seq"]]
            diffs = [abs(a["per_peptide"][k]["start_scores"][p]
                         - b["per_peptide"][k]["start_scores"][p])
                     for k in keys for p in ("solubility", "nonfouling", "hemolysis")]
            sd["%s_s%d" % (c, s)] = {"pairs": len(keys), "start_sequence_mismatches": len(mism),
                                     "max_abs_start_score_difference": max(diffs)}
    ok("0 start-sequence mismatches across all %d paired peptide-seeds"
       % sum(v["pairs"] for v in sd.values()),
       all(v["start_sequence_mismatches"] == 0 for v in sd.values()),
       {k: v["start_sequence_mismatches"] for k, v in sd.items()})
    worst = max(v["max_abs_start_score_difference"] for v in sd.values())
    ok("max |start-score difference| between the arms is 0.000e+00", worst == 0.0,
       "%.3e" % worst)
    out["single_difference"] = sd

    for ch in checks:
        print("[%s] %s" % ("PASS" if ch["pass"] else "FAIL", ch["check"]))
        print("        %s" % (ch["detail"],))
    failed = [ch for ch in checks if not ch["pass"]]
    print("\n%d/%d gates pass." % (len(checks) - len(failed), len(checks)))
    out["gate_checks"] = checks
    if failed:
        print("\nABORT: gates failed; no comparison computed.")
        return 1

    # ---------------------------------------------------------------- D5.1 feasible counts
    print("\n" + "=" * 78)
    print("D5.1  FEASIBLE COUNT PER SEED, PER ARM, PER CONTROLLER (of 73)")
    print("=" * 78)
    hdr = "%-10s %-7s %6s %6s %6s %9s %9s" % ("controller", "arm", "s0", "s1", "s2",
                                              "mean", "sd")
    print(hdr)
    print("-" * len(hdr))
    counts = {}
    for c in CONTROLLERS:
        for a in ARMS:
            v = [runs[(c, a, s)]["feasible"] for s in SEEDS]
            counts[(c, a)] = v
            print("%-10s %-7s %6d %6d %6d %9.2f %9.2f"
                  % (c, a, v[0], v[1], v[2], statistics.fmean(v), statistics.stdev(v)))
    rnd = [load_run(n) for n in RANDOM_060]
    rnd_counts = [r["feasible"] for r in rnd]
    print("-" * len(hdr))
    print("%-10s %-7s %s  mean %.2f  sd %.2f"
          % ("random", "floor", rnd_counts, statistics.fmean(rnd_counts),
             statistics.stdev(rnd_counts)))
    print("\nfloor for D5 is the empirical %.2f (%s)."
          % (statistics.fmean(rnd_counts), FLOOR_EMPIRICAL_NOTE))
    print("diagnostics only, NOT the baseline: per-start closed form %.4f, pooled-p %.4f"
          % (CLOSED_FORMS["per_start_closed_form"], CLOSED_FORMS["pooled_p_closed_form"]))
    out["D5_1_feasible"] = {"%s_%s" % (c, a): counts[(c, a)] for c in CONTROLLERS for a in ARMS}
    out["random_floor"] = {"per_seed": rnd_counts, "mean": statistics.fmean(rnd_counts),
                           "sd": statistics.stdev(rnd_counts),
                           "role": FLOOR_EMPIRICAL_NOTE,
                           "closed_forms_demoted_to_diagnostics": CLOSED_FORMS}

    # ---------------------------------------------------------------- D5.2 pairing
    print("\n" + "=" * 78)
    print("D5.2  SCORED AGAINST SCORE-BLIND, PAIRED BY PEPTIDE, SEED AS REPLICATE")
    print("=" * 78)
    print("the same three pairing schemes as the headline McNemar analysis.")
    pairing = {}
    for c in CONTROLLERS:
        fin = {a: {s: {k: v["final_feasible"]
                       for k, v in runs[(c, a, s)]["per_peptide"].items()} for s in SEEDS}
               for a in ARMS}
        keys = sorted(fin["scored"][0])
        # (i) consensus: each arm's per-peptide outcome is its majority over its 3 seeds
        cons = {a: {k: sum(fin[a][s][k] for s in SEEDS) >= 2 for k in keys} for a in ARMS}
        t_cons = mcnemar(cons["scored"], cons["blind"])
        # (ii) seed-index pairing
        t_seed = {s: mcnemar(fin["scored"][s], fin["blind"][s]) for s in SEEDS}
        # (iii) all pairs, 3 x 3
        allp = []
        for s1 in SEEDS:
            for s2 in SEEDS:
                t = mcnemar(fin["scored"][s1], fin["blind"][s2])
                allp.append({"pair": "scored_s%d vs blind_s%d" % (s1, s2), **t})
        pairing[c] = {"consensus": t_cons,
                      "consensus_counts": {a: sum(cons[a].values()) for a in ARMS},
                      "seed_index": {str(s): t_seed[s] for s in SEEDS},
                      "all_pairs": {"n_tests": len(allp),
                                    "p_min": min(x["p"] for x in allp),
                                    "p_max": max(x["p"] for x in allp), "all": allp}}
        print("\n-- %s" % c)
        print("   (i)  consensus (majority of 3 seeds): scored %d, blind %d of 73"
              % (pairing[c]["consensus_counts"]["scored"],
                 pairing[c]["consensus_counts"]["blind"]))
        print("        scored-only %d, blind-only %d, p = %.4g"
              % (t_cons["only_a"], t_cons["only_b"], t_cons["p"]))
        print("   (ii) seed-index pairing")
        for s in SEEDS:
            t = t_seed[s]
            print("        s%d: scored-only %2d, blind-only %2d, p = %.4g"
                  % (s, t["only_a"], t["only_b"], t["p"]))
        print("   (iii) all 9 pairs: p from %.4g to %.4g"
              % (pairing[c]["all_pairs"]["p_min"], pairing[c]["all_pairs"]["p_max"]))
    out["D5_2_pairing"] = pairing

    # each arm against the empirical floor, same three schemes
    floor_fin = {n: {r["seq_id"]: bool(r["final_feasible"])
                     for r in json.loads((FB / n / "results.json").read_text(
                         encoding="utf-8"))["rows"]} for n in RANDOM_060}
    print("\neach arm against the empirical random floor (consensus of the 10 random seeds)")
    cons_rnd = {k: sum(floor_fin[n][k] for n in RANDOM_060) >= 6
                for k in sorted(floor_fin[RANDOM_060[0]])}
    vs_floor = {}
    for c in CONTROLLERS:
        for a in ARMS:
            cons_arm = {k: sum(runs[(c, a, s)]["per_peptide"][k]["final_feasible"]
                               for s in SEEDS) >= 2
                        for k in sorted(runs[(c, a, 0)]["per_peptide"])}
            t = mcnemar(cons_rnd, cons_arm)
            vs_floor["%s_%s" % (c, a)] = t
            print("   %-10s %-7s arm-only %2d, random-only %2d, p = %.4g"
                  % (c, a, t["only_b"], t["only_a"], t["p"]))
    out["D5_2_vs_floor"] = vs_floor

    # ---------------------------------------------------------------- D5.3 cost
    print("\n" + "=" * 78)
    print("D5.3  BOTH COST AXES PER ARM, AND Sigma k_i")
    print("=" * 78)
    hdr = "%-10s %-7s %11s %11s %11s %9s %9s %9s" % (
        "controller", "arm", "llm_calls", "pred_calls", "cache_hits", "Sigma k", "max k",
        "retries")
    print(hdr)
    print("-" * len(hdr))
    cost = {}
    for c in CONTROLLERS:
        for a in ARMS:
            rs = [runs[(c, a, s)] for s in SEEDS]
            blk = {
                "llm_calls_per_seed": [r["llm_calls"] for r in rs],
                "llm_calls_total": sum(r["llm_calls"] for r in rs),
                "predictor_calls_per_seed": [r["predictor_calls"] for r in rs],
                "predictor_calls_total": sum(r["predictor_calls"] for r in rs),
                "cache_hits_total": sum(r["cache_hits"] for r in rs),
                "sum_k_per_seed": [r["sum_k"] for r in rs],
                "sum_k_total": sum(r["sum_k"] for r in rs),
                "max_k": max(r["max_k"] for r in rs),
                "retries_total": {k: sum(r["retries"].get(k, 0) for r in rs)
                                  for k in ("invalid", "revisited")},
                "nonpredictor_rejections_total": sum(r["nonpredictor_rejections"] for r in rs),
                "predictor_rejections_total": sum(r["predictor_rejections"] for r in rs),
            }
            cost[(c, a)] = blk
            print("%-10s %-7s %11d %11d %11d %9d %9d %9s"
                  % (c, a, blk["llm_calls_total"], blk["predictor_calls_total"],
                     blk["cache_hits_total"], blk["sum_k_total"], blk["max_k"],
                     blk["retries_total"]))
    print("\nparse retries are counted separately from search calls: the 'invalid' column")
    print("above is the parse/validation retry count, 'revisited' is the duplicate-proposal")
    print("retry count, and neither is a search call.")
    print("AUDIT 58.4 incidental count, rejections that are NOT predictor-derived:")
    for c in CONTROLLERS:
        for a in ARMS:
            print("   %-10s %-7s non-predictor %d, predictor-derived %d"
                  % (c, a, cost[(c, a)]["nonpredictor_rejections_total"],
                     cost[(c, a)]["predictor_rejections_total"]))
    out["D5_3_cost"] = {"%s_%s" % (c, a): cost[(c, a)] for c in CONTROLLERS for a in ARMS}

    # ---------------------------------------------------------------- D5.4 first proposal
    print("\n" + "=" * 78)
    print("D5.4  FIRST-PROPOSAL FEASIBILITY AGAINST THE BASE RATE AT THIS THRESHOLD")
    print("=" * 78)
    print("base rate at t_nf = 0.60: poolSUB %.4f, meanSUB %.4f"
          % (BASE_RATE["poolSUB"], BASE_RATE["meanSUB"]))
    hdr = "%-10s %-7s %8s %8s %10s %12s %12s" % (
        "controller", "arm", "n", "feasible", "rate", "vs poolSUB", "vs meanSUB")
    print(hdr)
    print("-" * len(hdr))
    firsts = {}
    for c in CONTROLLERS:
        for a in ARMS:
            vals = [v["first_proposal_feasible"]
                    for s in SEEDS for v in runs[(c, a, s)]["per_peptide"].values()
                    if v["first_proposal_feasible"] is not None]
            r = sum(vals) / len(vals)
            firsts["%s_%s" % (c, a)] = {"n": len(vals), "feasible": sum(vals), "rate": r,
                                        "ratio_vs_poolSUB": r / BASE_RATE["poolSUB"],
                                        "ratio_vs_meanSUB": r / BASE_RATE["meanSUB"]}
            print("%-10s %-7s %8d %8d %10.4f %11.2fx %11.2fx"
                  % (c, a, len(vals), sum(vals), r, r / BASE_RATE["poolSUB"],
                     r / BASE_RATE["meanSUB"]))
    rnd_first = []
    for r in rnd:
        rnd_first.extend(v["first_proposal_feasible"] for v in r["per_peptide"].values()
                         if v["first_proposal_feasible"] is not None)
    print("%-10s %-7s %8d %8d %10.4f %11.2fx %11.2fx"
          % ("random", "floor", len(rnd_first), sum(rnd_first),
             sum(rnd_first) / len(rnd_first),
             sum(rnd_first) / len(rnd_first) / BASE_RATE["poolSUB"],
             sum(rnd_first) / len(rnd_first) / BASE_RATE["meanSUB"]))
    out["D5_4_first_proposal"] = firsts
    out["D5_4_random_first_proposal"] = {"n": len(rnd_first), "feasible": sum(rnd_first),
                                         "rate": sum(rnd_first) / len(rnd_first)}

    # ---------------------------------------------------------------- D5.5 terminal margins
    print("\n" + "=" * 78)
    print("D5.5  TERMINAL MARGINS PER ARM (Part B machinery, at the run's own thresholds)")
    print("=" * 78)
    print("restricted to peptides that ended feasible; the non-feasible count is separate.")
    hdr = "%-10s %-7s %7s %9s %11s %11s %11s %11s" % (
        "controller", "arm", "n_feas", "n_infeas", "mean_m", "sd_m", "median_m", "mean_dm")
    print(hdr)
    print("-" * len(hdr))
    marg = {}
    for c in CONTROLLERS:
        for a in ARMS:
            vs = [v for s in SEEDS for v in runs[(c, a, s)]["per_peptide"].values()]
            fe = [v for v in vs if v["final_feasible"]]
            blk = {"n_total": len(vs), "n_feasible": len(fe),
                   "n_not_feasible": len(vs) - len(fe),
                   "terminal_m": dist([v["m"] for v in fe]),
                   "delta_m": dist([v["m"] - v["start_m"] for v in fe]),
                   "start_m": dist([v["start_m"] for v in vs]),
                   "per_seed_mean_m": [
                       statistics.fmean([v["m"] for v in runs[(c, a, s)]["per_peptide"].values()
                                         if v["final_feasible"]]) for s in SEEDS]}
            marg[(c, a)] = blk
            print("%-10s %-7s %7d %9d %11.6f %11.6f %11.6f %11.6f"
                  % (c, a, len(fe), len(vs) - len(fe), blk["terminal_m"]["mean"],
                     blk["terminal_m"]["sd"], blk["terminal_m"]["median"],
                     blk["delta_m"]["mean"]))
    print("\nper-seed mean terminal margin, so the ordering is not read off a pooled value:")
    for c in CONTROLLERS:
        for a in ARMS:
            print("   %-10s %-7s %s" % (c, a, ["%.6f" % x for x in marg[(c, a)]["per_seed_mean_m"]]))
    out["D5_5_margins"] = {"%s_%s" % (c, a): marg[(c, a)] for c in CONTROLLERS for a in ARMS}

    # ---------------------------------------------------------------- D5.7 identity
    print("\n" + "=" * 78)
    print("D5.7  SERVED MODEL IDS, git_sha, AND model_id_pinned")
    print("=" * 78)
    hdr = "%-34s %-18s %-18s %-10s %-6s" % ("run", "requested", "served", "git_sha", "dirty")
    print(hdr)
    print("-" * len(hdr))
    ident = {}
    for c in CONTROLLERS:
        for a in ARMS:
            for s in SEEDS:
                r = runs[(c, a, s)]
                pinned = r["manifest"]["config"].get("provider", {}).get("model_id_pinned")
                if pinned is None:
                    pinned = r["manifest"]["config"].get("model_id_pinned")
                ident[r["run"]] = {"requested": r["model_requested"], "served": r["model_served"],
                                   "git_sha": r["git_sha"], "git_dirty": r["git_dirty"],
                                   "model_id_pinned": pinned}
                print("%-34s %-18s %-18s %-10s %-6s"
                      % (r["run"], r["model_requested"], r["model_served"],
                         str(r["git_sha"])[:10], r["git_dirty"]))
    print("\nmodel_id_pinned: %s"
          % {k: v["model_id_pinned"] for k, v in ident.items()
             if v["model_id_pinned"] is not True})
    out["D5_7_identity"] = ident

    if args.out_csv:
        cols = ["controller", "arm", "seed", "run", "seq_id", "start_seq", "final_seq",
                "final_feasible", "stop_reason", "rounds", "k_i",
                "first_proposal_feasible", "start_m", "m", "m_nf", "m_sol", "m_hem"]
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            w.writeheader()
            for c in CONTROLLERS:
                for a in ARMS:
                    for s in SEEDS:
                        r = runs[(c, a, s)]
                        for sid, v in sorted(r["per_peptide"].items()):
                            w.writerow({"controller": c, "arm": a, "seed": s, "run": r["run"],
                                        "seq_id": sid,
                                        **{k: v[k] for k in cols if k in v}})
        print("\nwrote %s" % args.out_csv)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(out, fh, indent=2)
        print("wrote %s" % args.out_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
