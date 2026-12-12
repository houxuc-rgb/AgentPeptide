"""Budget-matched random-substitution control for the feedback_refinement pilot.

PRIMARY COMPARISON (user decision, 2026-11-26): random search over the start sequence's
single-substitution neighbourhood, with the submitted agent demoted to a secondary reference.

The question is: at an equal number of EVALUATED CANDIDATES k = 1..5, how often does each
method hold a sequence that passes all three thresholds?

HOW THE RANDOM CONTROL IS COMPUTED
----------------------------------
The control samples distinct neighbours of the START sequence uniformly without replacement.
For a neighbourhood of N sequences containing F feasible ones, the probability that k draws
contain at least one feasible sequence is exact, so no sampling is done and there is no Monte
Carlo noise:

    P(feasible within k) = 1 - C(N - F, k) / C(N, k)

This is the hypergeometric complement, not an estimate. It is also the probability that the
control HOLDS a feasible sequence at budget k, because a feasible draw is never discarded.

Every neighbour score comes from PredictorProxy (CLAUDE.md constraint 1) and every
feasibility verdict from scoring.is_feasible (constraint 2). The proxy runs against a COPY of
experiments/cache/predictions_released.sqlite, so the shared cache is never written to; all
95 neighbours of all 5 starts are already in it, so this script performs 0 predictor forwards.
It asserts that: a non-zero forward count means the cache changed and the run aborts rather
than silently spending GPU on an "analysis".

HOW THE NEW LOOP'S CURVE IS READ
--------------------------------
From each run's trace.jsonl: the budget-k verdict is the feasibility of the sequence the loop
RETAINS after at most k evaluated candidates. A feasible candidate is always accepted by
accept_candidate, so the curve is a step at the first feasible candidate's round and stays 1
afterwards ("if a feasible sequence is found early, later budget tiers inherit it", as
specified). Feasibility is recomputed here from the trace's recorded scores via scoring, not
read from any accept_reason.

SEARCH SPACES ARE NOT THE SAME -- THIS IS NOT A FAIR FIGHT IN THE CONTROL'S FAVOUR
----------------------------------------------------------------------------------
The control only ever looks at Hamming-distance-1 neighbours of the START. The new loop moves
its parent on every accepted candidate, so by round k it can be at distance up to k. The two
curves are therefore matched on BUDGET and on the predictor, and NOT on the reachable set. A
distance-moving random control (random walk with a pre-declared acceptance rule) is the right
second control and is deliberately not invented here: its acceptance rule has to be fixed
before it is run, or it becomes a tuned comparator.

Usage (from the repository root, with AGENTP_HARNESS_CONFIG and AGENTP_RELEASED_DIR set):

    python -m experiments.feedback_refine.analysis_random_control \
        --run experiments/feedback_refine/runs/feedback_luna_pilot5_s0 \
        --run experiments/feedback_refine/runs/feedback_luna_pilot5_s1 \
        --run experiments/feedback_refine/runs/feedback_luna_pilot5_s2 \
        --out experiments/feedback_refine/analysis/random_control_pilot5.json
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AA = "ACDEFGHIKLMNPQRSTVWY"
SHARED_CACHE = ROOT / "experiments" / "cache" / "predictions_released.sqlite"
MAX_K = 5


def neighbours(seq: str) -> list[str]:
    """Every single substitution of ``seq``, in a fixed order (position, then residue)."""
    out = []
    for i, cur in enumerate(seq):
        for a in AA:
            if a != cur:
                out.append(seq[:i] + a + seq[i + 1:])
    return out


def p_hit_within_k(n_total: int, n_feasible: int, k: int) -> float:
    """P(at least one of k draws without replacement is feasible). Exact."""
    if n_feasible <= 0:
        return 0.0
    if k >= n_total - n_feasible + 1:
        return 1.0
    return 1.0 - math.comb(n_total - n_feasible, k) / math.comb(n_total, k)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, type=Path,
                    help="an LLM-proposer run directory (results.json + trace.jsonl)")
    ap.add_argument("--rc-run", action="append", default=[], type=Path,
                    help="a moving random-proposal control run directory (same loop, random "
                         "proposer). Given these, the primary contrast becomes LLM vs random "
                         "proposal at matched budget, and the distance-1 closed form is "
                         "reported as the static reference it is.")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--released-dir", default=None)
    ap.add_argument("--work-cache", type=Path, default=None,
                    help="where to copy the shared cache (default: next to --out)")
    a = ap.parse_args(argv)

    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.predictors import PROPERTIES, PredictorProxy

    if scoring.PREDICTOR != "released" or scoring.HEMOLYSIS_SCALE != "prob":
        print(f"STOP: harness config is predictor={scoring.PREDICTOR} "
              f"scale={scoring.HEMOLYSIS_SCALE}; the pilot runs are released/prob and the "
              "curves would not be comparable", file=sys.stderr)
        return 2

    def load(dirs):
        out = []
        for d in dirs:
            res = json.loads((d / "results.json").read_text(encoding="utf-8"))
            trace = [json.loads(l) for l in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            out.append({"dir": str(d), "results": res, "trace": trace, "manifest": man})
        return out

    runs, rc_runs = load(a.run), load(a.rc_run)
    for r in rc_runs:
        if r["results"]["method"] != "random_proposal_control":
            print(f"STOP: {r['dir']} has method {r['results']['method']!r}, not "
                  "'random_proposal_control'", file=sys.stderr)
            return 2
    for r in runs:
        if r["results"]["method"] != "feedback_refinement":
            print(f"STOP: {r['dir']} has method {r['results']['method']!r}, not "
                  "'feedback_refinement'", file=sys.stderr)
            return 2

    starts = {}
    for r in runs + rc_runs:
        for row in r["results"]["rows"]:
            prev = starts.setdefault(row["seq_id"], row["start_seq"])
            if prev != row["start_seq"]:
                print(f"STOP: {row['seq_id']} has two different start sequences across runs "
                      f"({prev!r}, {row['start_seq']!r})", file=sys.stderr)
                return 2

    # --- the control's feasibility counts, through the proxy, off a private cache copy -------
    a.out.parent.mkdir(parents=True, exist_ok=True)
    work = a.work_cache or (a.out.parent / "predictions_readonly_copy.sqlite")
    if not SHARED_CACHE.is_file():
        print(f"STOP: no cache at {SHARED_CACHE}", file=sys.stderr)
        return 2
    shutil.copyfile(SHARED_CACHE, work)
    budget = Budget()
    proxy = PredictorProxy(budget, work, predictor="released", released_dir=a.released_dir)
    neigh = {}
    try:
        budget.start()
        for seq_id, start in sorted(starts.items()):
            nb = neighbours(start)
            scored = proxy.predict(nb + [start], PROPERTIES)
            feas = [s for s in nb if scoring.is_feasible(scored[s]["solubility"],
                                                         scored[s]["nonfouling"],
                                                         scored[s]["hemolysis"])]
            sstart = scored[start]
            neigh[seq_id] = {
                "start_seq": start,
                "start_feasible": scoring.is_feasible(sstart["solubility"], sstart["nonfouling"],
                                                      sstart["hemolysis"]),
                "start_failing": scoring.failing_properties(sstart["solubility"],
                                                            sstart["nonfouling"],
                                                            sstart["hemolysis"]),
                "n_neighbours": len(nb),
                "n_feasible_neighbours": len(feas),
                "feasible_fraction": len(feas) / len(nb),
                "p_random_within_k": {str(k): p_hit_within_k(len(nb), len(feas), k)
                                      for k in range(1, MAX_K + 1)},
            }
        budget.stop()
    finally:
        proxy.close()
    model_versions = dict(proxy.model_versions)
    if budget.predictor_calls:
        print(f"STOP: {budget.predictor_calls} predictor forwards; this analysis must be "
              "cache-only. The neighbourhood cache no longer covers these starts.",
              file=sys.stderr)
        return 2
    if any(v["start_feasible"] for v in neigh.values()):
        print("STOP: a start sequence is already feasible; a rescue curve is meaningless for it",
              file=sys.stderr)
        return 2

    # --- each arm's step curve, recomputed from the traces ----------------------------------
    fatal: list[str] = []

    def read_arm(run_list):
        """Per-run rows with the budget-k verdict, for either arm. Same code both sides."""
        per_run = []
        for r in run_list:
            rows = []
            for row in r["results"]["rows"]:
                sid = row["seq_id"]
                cands = [e for e in r["trace"]
                         if e["seq_id"] == sid and e["event"] == "evaluate" and e["round"] >= 1]
                first = None
                for e in cands:
                    s = e["scores"]
                    if scoring.is_feasible(s["solubility"], s["nonfouling"], s["hemolysis"]):
                        first = e["round"]
                        break
                if first is None and row["final_feasible"]:
                    fatal.append(f"{r['dir']} {sid}: final_feasible but no evaluated candidate "
                                 "in the trace is feasible")
                # Where the rescue was found, relative to the STATIC control's reachable set.
                # A rescue at Hamming distance >= 2 from the start is outside the distance-1
                # closed form's space at every k.
                fseq = next((e["candidate_seq"] for e in cands if e["round"] == first), None)
                ham = (sum(1 for x, y in zip(starts[sid], fseq) if x != y)
                       if fseq is not None else None)
                rows.append({
                    "seq_id": sid,
                    "n_candidates_evaluated": len(cands),
                    "first_feasible_candidate": first,
                    "first_feasible_seq": fseq,
                    "first_feasible_hamming_from_start": ham,
                    "feasible_within_k": {str(k): bool(first is not None and first <= k)
                                          for k in range(1, MAX_K + 1)},
                    "stop_reason": row["stop_reason"],
                    "stop_detail": row.get("stop_detail"),
                    "final_seq": row["final_seq"],
                    "delta_S": row["final_scores"]["S"] - row["start_scores"]["S"],
                })
            ex = r["manifest"]["extra"]
            rec = Path(r["dir"]) / "llm_responses.jsonl"
            per_run.append({
                "dir": r["dir"],
                "exp_id": r["results"]["exp_id"],
                "method": r["results"]["method"],
                "seed": r["manifest"]["seed"],
                "inner_llm_served": r["manifest"]["model_versions"].get("inner_llm_served"),
                "predictor_calls_this_run": ex["predictor_calls_this_run"],
                "cache_hit_rate_this_run": ex["cache_hit_rate_this_run"],
                "llm_calls": (sum(1 for _ in rec.open(encoding="utf-8")) if rec.exists()
                              else r["manifest"]["budget"]["llm_calls"]),
                "candidates_total": sum(x["n_candidates_evaluated"] for x in rows),
                "rows": rows,
            })
        return per_run

    per_run, rc_per_run = read_arm(runs), read_arm(rc_runs)
    if fatal:
        for f in fatal:
            print(f"STOP: {f}", file=sys.stderr)
        return 2

    seq_ids = sorted(starts)

    def per_seed(arm_runs, sid, k):
        return [next(x for x in run["rows"] if x["seq_id"] == sid)["feasible_within_k"][str(k)]
                for run in arm_runs]

    curves = {"k": list(range(1, MAX_K + 1)), "per_peptide": {}, "pooled": {}}
    for sid in seq_ids:
        ks = range(1, MAX_K + 1)
        llm = {str(k): per_seed(per_run, sid, k) for k in ks}
        rc = {str(k): per_seed(rc_per_run, sid, k) for k in ks}
        curves["per_peptide"][sid] = {
            "static_random_p": neigh[sid]["p_random_within_k"],
            "llm_feasible_per_seed": llm,
            "llm_rate": {k: (sum(v) / len(v) if v else None) for k, v in llm.items()},
            "moving_random_feasible_per_seed": rc,
            "moving_random_rate": {k: (sum(v) / len(v) if v else None) for k, v in rc.items()},
        }
    for k in range(1, MAX_K + 1):
        kk = str(k)
        llm_n = [sum(1 for x in run["rows"] if x["feasible_within_k"][kk]) for run in per_run]
        rc_n = [sum(1 for x in run["rows"] if x["feasible_within_k"][kk]) for run in rc_per_run]
        curves["pooled"][kk] = {
            # expected NUMBER of peptides rescued, not a per-peptide probability
            "static_random_expected_rescued":
                sum(neigh[s]["p_random_within_k"][kk] for s in seq_ids),
            "static_random_mean_p_per_peptide":
                sum(neigh[s]["p_random_within_k"][kk] for s in seq_ids) / len(seq_ids),
            "llm_rescued_per_seed": llm_n,
            "llm_mean_rescued": (sum(llm_n) / len(llm_n) if llm_n else None),
            "moving_random_rescued_per_seed": rc_n,
            "moving_random_mean_rescued": (sum(rc_n) / len(rc_n) if rc_n else None),
        }

    def hams_of(arm_runs):
        h = [x["first_feasible_hamming_from_start"] for r in arm_runs for x in r["rows"]
             if x["first_feasible_hamming_from_start"] is not None]
        return {"n_rescues": len(h),
                "hamming_histogram": {str(v): h.count(v) for v in sorted(set(h))},
                "n_rescues_at_distance_1": sum(1 for v in h if v == 1)}

    reach = {
        "llm_arm": hams_of(per_run),
        "moving_random_arm": hams_of(rc_per_run),
        "note": "Rescues at Hamming distance >= 2 from the start lie outside the STATIC "
                "distance-1 closed form's search space at every k. The moving random control "
                "has no such restriction: it walks with the parent, which is why it, and not "
                "the closed form, is the comparator for the proposer question.",
    }

    out = {
        "analysis": "llm_vs_random_proposal_at_matched_candidate_budget",
        "primary_question": "With the same predictor feedback, the same target rule and the "
                            "same acceptance rule, is an LLM proposal better than a random "
                            "one?",
        "rescue_reachability": reach,
        "generated_from": [r["dir"] for r in runs],
        "generated_from_rc": [r["dir"] for r in rc_runs],
        "n_peptides": len(seq_ids),
        "max_k": MAX_K,
        "predictor": scoring.PREDICTOR,
        "hemolysis_scale": scoring.HEMOLYSIS_SCALE,
        "thresholds": {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN,
                       "hem_max": scoring.HEM_MAX},
        "model_versions": model_versions,
        "predictor_forwards_by_this_analysis": budget.predictor_calls,
        "cache_hits_by_this_analysis": budget.cache_hits,
        "cache_copy": str(work),
        "static_control": {
            "space": "single_substitution_neighbourhood_of_START_only",
            "sampling": "uniform_without_replacement",
            "probability": "exact hypergeometric complement, no Monte Carlo",
            "role": "secondary reference only; it cannot move its parent, so it is not the "
                    "comparator for the proposer question",
            "per_peptide": neigh,
        },
        "llm_runs": per_run,
        "moving_random_runs": rc_per_run,
        "curves": curves,
        "caveats": [
            "The moving random control shares target selection, acceptance, patience, the "
            "5-candidate cap, the predictor and the thresholds with the LLM arm by "
            "inheritance; only the proposer differs. It is the arm the primary claim rests on.",
            "Two asymmetries favour the random control: sampling without replacement from the "
            "unevaluated pool means it can never propose a revisit or an invalid edit (the LLM "
            "arm spends up to 3 proposal attempts per round when it does), and it makes no LLM "
            "call at all. The arms are matched on evaluated candidates, never on LLM spend.",
            "The STATIC distance-1 closed form stays at Hamming distance 1 from the start, "
            "while both running arms can reach distance k by round k. It is matched on budget "
            "and predictor, not on the reachable set, and its pooled figure is an expected "
            "NUMBER of peptides rescued, not a per-peptide probability.",
            "Replicate counts differ by arm and both are pilot-sized: the LLM arm has 3 seeds, "
            "the random arm 5. A 5-seed mean on 5 peptides is an estimate, not an effect size.",
            "5 peptides, the first quartile of the 20-peptide subset. Not the pre-registered "
            "20, and not a result.",
            "Cost comparison is in evaluated candidates. Cache-miss forwards differ between "
            "runs because every run creates a fresh cache; this analysis itself ran against a "
            "copy of the warm shared cache and performed zero forwards.",
        ],
    }
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ console summary
    print("=" * 78)
    print(f"predictor {scoring.PREDICTOR} / scale {scoring.HEMOLYSIS_SCALE} / thresholds "
          f"sol>={scoring.SOL_MIN} nf>={scoring.NF_MIN} hem<={scoring.HEM_MAX}")
    print(f"this analysis: {budget.predictor_calls} forwards, {budget.cache_hits} cache hits")
    print()
    print("single-substitution neighbourhood of each start (19 x length):")
    print(f"  {'seq_id':8} {'start':7} {'failing':24} {'feasible nbrs':>13}")
    for sid in seq_ids:
        v = neigh[sid]
        print(f"  {sid:8} {v['start_seq']:7} {','.join(v['start_failing']):24} "
              f"{v['n_feasible_neighbours']:3}/{v['n_neighbours']:<3}  "
              f"({v['feasible_fraction']:.1%})")
    print()
    n_llm, n_rc = len(per_run), len(rc_per_run)
    print(f"fraction of seeds rescued by budget k   LLM ({n_llm} seeds) / "
          f"moving random ({n_rc} seeds)   [static distance-1 p]")
    print("  " + f"{'seq_id':8}" + "".join(f"  k={k}{'':>13}" for k in range(1, MAX_K + 1)))
    for sid in seq_ids:
        c = curves["per_peptide"][sid]
        cells = []
        for k in range(1, MAX_K + 1):
            kk = str(k)
            lr, rr = c["llm_rate"][kk], c["moving_random_rate"][kk]
            cells.append(f"  {lr:.2f}/{rr:.2f} [{c['static_random_p'][kk]:.3f}]"
                         if rr is not None else f"  {lr:.2f}/  -  [{c['static_random_p'][kk]:.3f}]")
        print(f"  {sid:8}" + "".join(cells))
    print()
    print(f"pooled over the {len(seq_ids)} peptides (number of the {len(seq_ids)} rescued):")
    print(f"  {'k':>2}  {'LLM per seed':>14} {'mean':>5}   {'random per seed':>19} {'mean':>5}"
          f"   {'static exp.':>11}")
    for k in range(1, MAX_K + 1):
        p = curves["pooled"][str(k)]
        rcm = p["moving_random_mean_rescued"]
        print(f"  {k:>2}  {str(p['llm_rescued_per_seed']):>14} "
              f"{p['llm_mean_rescued']:>5.2f}   "
              f"{str(p['moving_random_rescued_per_seed']):>19} "
              f"{(f'{rcm:.2f}' if rcm is not None else '-'):>5}   "
              f"{p['static_random_expected_rescued']:>11.2f}")
    print()
    for label, h in (("LLM arm", reach["llm_arm"]), ("moving random arm", reach["moving_random_arm"])):
        print(f"{label}: {h['n_rescues']} rescues, Hamming from start {h['hamming_histogram']}, "
              f"at distance 1: {h['n_rescues_at_distance_1']}")
    print()
    for r in per_run + rc_per_run:
        print(f"  {r['exp_id']:26} seed {r['seed']}  candidates {r['candidates_total']:3}  "
              f"forwards {r['predictor_calls_this_run']:3}  "
              f"cache_hit_rate {r['cache_hit_rate_this_run']:.3f}  "
              f"llm_calls {r['llm_calls']:3}  served {r['inner_llm_served']}")
    print()
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
