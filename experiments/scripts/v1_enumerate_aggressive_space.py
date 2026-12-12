"""Enumerate and score the FULL aggressive edit space of each v1 start (A1 / A2 / issue 8).

    $env:AGENTP_HARNESS_CONFIG = 'experiments/config/harness_released.toml'
    $env:AGENTP_RELEASED_DIR   = 'F:\\google_download\\checkpoints_v1'
    .venv/Scripts/python.exe -m experiments.scripts.v1_enumerate_aggressive_space

Which edits are enumerated is READ FROM THE AGGRESSIVE CONFIG (`[policy] edit_types`), not
assumed: the script loads agent_aggressive.toml, maps each declared type to its enumerator,
and aborts on a type it has no enumerator for rather than silently covering less than the
arm can do.

Substitutions are NOT re-scored: they already exist in
experiments/runs/v1_neighbourhoods_73__20261127T041737Z/neighbours.jsonl, from the same
predictor, the same checkpoints and the same starts file, whose sha256s this script checks
before reusing them.  Only insertions and deletions are new work.  Nothing is written into
that earlier run directory (CLAUDE.md constraint 4).

Why this matters beyond bookkeeping: 0.208 is the base feasible rate of the SUBSTITUTION
neighbourhood, so it is the right denominator for the conservative arm only.  The
aggressive arm proposes in a larger space, and the pooled rate of that larger space is its
denominator.  Reporting the aggressive arm against 0.208 would compare it with a null model
it never drew from.

Every prediction goes through PredictorProxy (constraint 1); S, thresholds and feasibility
come only from scoring.py (constraint 2); the edits come only from tools/mutation.py, the
same surface the arm's proposer uses.  Exhaustive, so deterministic; the seed is recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_RELEASED = ROOT / "experiments/config/harness_released.toml"
AGGRESSIVE = ROOT / "experiments/config/agent_aggressive.toml"
SUBS_RUN = ROOT / "experiments/runs/v1_neighbourhoods_73__20261127T041737Z"
STARTS = ROOT / "data/starts_v1_73.json"
CACHE = ROOT / "experiments/cache/predictions_released_v1.sqlite"

EXPECT_HARNESS_SHA = "1c31621c024e20b0394388d12ba99518d367cc8da0f16bf262c555376bff54ac"
EXPECT_STARTS_SHA = "a96fb02ede19df9b52e5ffa84d5d55fbc13513fea14f192327fb97820a114039"
AA = "ACDEFGHIKLMNPQRSTVWY"

os.environ.setdefault("AGENTP_HARNESS_CONFIG", str(CONFIG_RELEASED))


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def enum_insertions(seq: str):
    """All 20*(L+1) insertion OPERATIONS, position-major (position L appends)."""
    from tools import mutation
    for pos in range(len(seq) + 1):
        for aa in AA:
            e = mutation.insert(seq, pos, aa)
            yield {"operation": "insertion", "position": pos, "from": None, "to": aa,
                   "sequence": e["mutated_sequence"],
                   "length_before": e["length_before"], "length_after": e["length_after"]}


def enum_deletions(seq: str):
    """All L deletion OPERATIONS."""
    from tools import mutation
    for pos in range(len(seq)):
        e = mutation.delete(seq, pos)
        yield {"operation": "deletion", "position": pos, "from": e["original"], "to": None,
               "sequence": e["mutated_sequence"],
               "length_before": e["length_before"], "length_after": e["length_after"]}


ENUMERATORS = {"insertion": enum_insertions, "deletion": enum_deletions}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="smoke only: first N starts")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    got = sha256_file(CONFIG_RELEASED)
    if got != EXPECT_HARNESS_SHA:
        sys.exit(f"STOP: harness config sha256 {got} != pinned {EXPECT_HARNESS_SHA}")
    starts_sha = sha256_file(STARTS)
    if starts_sha != EXPECT_STARTS_SHA:
        sys.exit(f"STOP: starts sha256 {starts_sha} != expected {EXPECT_STARTS_SHA}")

    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.checkpoints import verify
    from experiments.harness.manifest import unique_run_dir, write_manifest
    from experiments.harness.optimizers.agent import load_agent_config
    from experiments.harness.predictors import PROPERTIES, PredictorProxy

    # --- what the aggressive arm is actually allowed to do, from its own config
    agg = load_agent_config(AGGRESSIVE)
    declared = list(agg.policy.edit_types)
    print("aggressive edit_types (from config):", declared)
    print("aggressive round_budget (from config):", agg.policy.round_budget)
    print("aggressive proposer/acceptance/target:", agg.policy.proposer,
          agg.policy.acceptance, agg.policy.target_selection)
    unknown = [t for t in declared if t != "substitution" and t not in ENUMERATORS]
    if unknown:
        sys.exit(f"STOP: the config declares edit types with no enumerator here: {unknown}. "
                 "Add the enumerator or report; do not silently enumerate a smaller space.")
    if "substitution" not in declared:
        sys.exit("STOP: the config does not declare substitution; the reuse below assumes it")

    # --- reuse the substitution enumeration, after checking it is the same experiment
    subs_man = json.loads((SUBS_RUN / "manifest.json").read_text(encoding="utf-8"))
    if subs_man["config"]["harness_config_sha256"] != EXPECT_HARNESS_SHA:
        sys.exit("STOP: the substitution run used a different harness config")
    if subs_man["config"]["starts_file_sha256"] != EXPECT_STARTS_SHA:
        sys.exit("STOP: the substitution run used a different starts file")
    ckpt_sha = verify("released")
    if subs_man["config"]["checkpoint_sha256"] != ckpt_sha:
        sys.exit("STOP: the substitution run used different checkpoints; re-enumerate "
                 "substitutions instead of mixing predictors")

    starts = json.loads(STARTS.read_text(encoding="utf-8"))["starts"]
    if a.limit:
        starts = starts[: a.limit]
    keep = {s["seq_id"] for s in starts}

    subs: dict[str, list[dict]] = {}
    for line in (SUBS_RUN / "neighbours.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["seq_id"] in keep:
            subs.setdefault(r["seq_id"], []).append(r)

    budget = Budget()
    px = PredictorProxy(budget, CACHE, batch_size=a.batch)
    run_dir = unique_run_dir(ROOT / "experiments/runs", "v1_aggressive_space_73")
    run_dir.mkdir(parents=True, exist_ok=True)
    print("run dir:", run_dir)
    print("reusing substitutions from:", SUBS_RUN.name)

    budget.start()
    per_start, by_type, by_dlen = [], {}, {}
    fh = (run_dir / "edits.jsonl").open("w", encoding="utf-8")
    try:
        for i, s in enumerate(starts, 1):
            sid, start = s["seq_id"], s["sequence"].strip().upper()
            ops = []
            for t in declared:
                if t == "substitution":
                    continue
                ops.extend(ENUMERATORS[t](start))
            # Dedupe by (type, resulting sequence): inserting X next to an existing X, or
            # deleting one of two identical adjacent residues, yields the same sequence from
            # two different operations.  The arm can only be credited with reaching a
            # SEQUENCE, so the rate's denominator counts distinct sequences; the operation
            # count is reported alongside so the two are never confused.
            seen, uniq = set(), []
            for o in ops:
                k = (o["operation"], o["sequence"])
                if k in seen or o["sequence"] == start:
                    continue
                seen.add(k)
                uniq.append(o)
            n_ops = len(ops)

            scored = {}
            seqs = [o["sequence"] for o in uniq]
            for j in range(0, len(seqs), a.chunk):
                part = seqs[j: j + a.chunk]
                pred = px.predict(part, PROPERTIES)
                for q in part:
                    scored[q] = scoring.score_record(pred[q])

            rows = []
            for o in uniq:
                sc = scored[o["sequence"]]
                f = scoring.is_feasible(sc["solubility"], sc["nonfouling"], sc["hemolysis"])
                rec = {"seq_id": sid, "pool": s["pool"], "start_seq": start,
                       "candidate": o["sequence"], "edit_type": o["operation"],
                       "position": o["position"], "from": o["from"], "to": o["to"],
                       "length_before": o["length_before"], "length_after": o["length_after"],
                       "length_delta": o["length_after"] - o["length_before"],
                       "solubility": sc["solubility"], "nonfouling": sc["nonfouling"],
                       "hemolysis": sc["hemolysis"], "S": sc["S"], "feasible": f}
                rows.append(rec)
                fh.write(json.dumps(rec) + "\n")

            # substitutions from the earlier run, normalised onto the same record shape
            for r in subs[sid]:
                rows.append({"seq_id": sid, "edit_type": "substitution",
                             "candidate": r["neighbour"], "length_delta": 0,
                             "feasible": r["feasible"], "S": r["S"]})

            for r in rows:
                d = by_type.setdefault(r["edit_type"], [0, 0])
                d[0] += 1
                d[1] += bool(r["feasible"])
                d2 = by_dlen.setdefault(r["length_delta"], [0, 0])
                d2[0] += 1
                d2[1] += bool(r["feasible"])

            n_all = len(rows)
            f_all = sum(bool(r["feasible"]) for r in rows)
            rec = {"seq_id": sid, "pool": s["pool"], "start_seq": start, "length": len(start),
                   "n_ops_new": n_ops, "n_unique_new": len(uniq),
                   "n_substitutions": len(subs[sid]), "n_candidates_total": n_all,
                   "n_feasible_total": f_all, "feasible_fraction_total": f_all / n_all}
            for t in declared:
                grp = [r for r in rows if r["edit_type"] == t]
                rec[f"n_{t}"] = len(grp)
                rec[f"f_{t}"] = sum(bool(r["feasible"]) for r in grp)
                rec[f"rate_{t}"] = (rec[f"f_{t}"] / len(grp)) if grp else None
            per_start.append(rec)
            if i % 10 == 0 or i == len(starts):
                print("  %3d/%d %-9s ops=%-4d uniq=%-4d total=%-4d feas=%-4d  fwd=%d cache=%d "
                      "%.0fs" % (i, len(starts), sid, n_ops, len(uniq), n_all, f_all,
                                 budget.predictor_calls, budget.cache_hits,
                                 budget.wall_clock_s), flush=True)
    finally:
        fh.close()
        budget.stop()

    with (run_dir / "per_start.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_start[0]))
        w.writeheader()
        w.writerows(per_start)

    tot = sum(p["n_candidates_total"] for p in per_start)
    feas = sum(p["n_feasible_total"] for p in per_start)
    summary = {
        "n_starts": len(per_start), "edit_types": declared,
        "round_budget_aggressive": agg.policy.round_budget,
        "aggressive_proposer": agg.policy.proposer,
        "aggressive_acceptance": agg.policy.acceptance,
        "aggressive_target_selection": agg.policy.target_selection,
        "n_candidates_total": tot, "n_feasible_total": feas,
        "pooled_base_rate_aggressive_space": feas / tot,
        "per_start_base_rate_aggressive_space":
            statistics.mean(p["feasible_fraction_total"] for p in per_start),
        "per_start_base_rate_median":
            statistics.median(p["feasible_fraction_total"] for p in per_start),
        "by_edit_type": {t: {"n": v[0], "feasible": v[1], "rate": v[1] / v[0]}
                         for t, v in sorted(by_type.items())},
        "by_length_delta": {str(k): {"n": v[0], "feasible": v[1], "rate": v[1] / v[0]}
                            for k, v in sorted(by_dlen.items())},
        "starts_with_at_least_one_feasible":
            sum(1 for p in per_start if p["n_feasible_total"] > 0),
        "per_start_rate_by_length": {
            str(L): {"n_starts": len(g),
                     "mean_rate": statistics.mean(x["feasible_fraction_total"] for x in g)}
            for L, g in sorted(
                {p["length"]: [q for q in per_start if q["length"] == p["length"]]
                 for p in per_start}.items())},
        "note_length_delta_equals_type": (
            "For a SINGLE edit, length_delta partitions the space exactly as edit_type does "
            "(-1 deletion, 0 substitution, +1 insertion), so the two groupings below are the "
            "same partition under two names, not independent evidence."),
        "note_denominator": (
            "pooled_base_rate_aggressive_space is the aggressive arm's denominator. The "
            "0.208 figure is the substitution-only rate and applies to the conservative arm."),
        "predictor_calls_this_run": budget.predictor_calls,
        "cache_hits_this_run": budget.cache_hits,
        "substitutions_reused_from": SUBS_RUN.name,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    write_manifest(
        run_dir, exp_id=run_dir.name, seed=a.seed, budget=budget, repo=str(ROOT),
        config={"task": "full aggressive edit space (substitution + insertion + deletion) "
                        "of the 73 v1 starts",
                "edit_types_source": str(AGGRESSIVE.relative_to(ROOT)),
                "agent_config_sha256": agg.file_sha256,
                "edit_types": declared, "round_budget": agg.policy.round_budget,
                "harness_config_sha256": got, "starts_file_sha256": starts_sha,
                "checkpoint_sha256": ckpt_sha,
                "substitutions_reused_run": SUBS_RUN.name,
                "substitutions_reused_sha256": sha256_file(SUBS_RUN / "neighbours.jsonl"),
                "mutation_surface": "tools/mutation.py",
                "mutation_py_sha256": sha256_file(ROOT / "tools/mutation.py")},
        model_versions=px.model_versions,
        extra={"summary": summary, "predictor": "released",
               "hemolysis_scale": scoring.HEMOLYSIS_SCALE,
               "predictor_calls_this_run": budget.predictor_calls,
               "cache_hits_this_run": budget.cache_hits,
               "notice": "Exhaustive enumeration, read-only with respect to every earlier "
                         "run; substitutions are reused, not re-scored."})
    px.close()

    print("\npooled base rate, AGGRESSIVE space: %.4f  (substitution-only reference: 0.2080)"
          % summary["pooled_base_rate_aggressive_space"])
    print("per-start mean: %.4f   median: %.4f"
          % (summary["per_start_base_rate_aggressive_space"],
             summary["per_start_base_rate_median"]))
    print("by edit type:", json.dumps(summary["by_edit_type"]))
    print("by length delta:", json.dumps(summary["by_length_delta"]))
    print("starts with >=1 feasible:", summary["starts_with_at_least_one_feasible"], "/",
          summary["n_starts"])
    print("forwards:", budget.predictor_calls, "cache hits:", budget.cache_hits,
          "wall: %.0fs" % budget.wall_clock_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
