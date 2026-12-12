"""Per-target-residue effect of a single substitution, as the RELEASED predictor sees it.

WHY THIS EXISTS
---------------
The W-reminder arm (``w_reminder_pilot.py``) nudges the proposer toward tryptophan.  Before
any such arm's outcome can be read, one has to know what the predictor already thinks about
the residue being nudged: if W substitutions score well on this predictor, then an arm that
proposes more W will "win" on predicted feasibility by construction, and the result measures
the predictor's preference, not a design improvement.

This script answers that from the enumerated neighbourhoods already in the cache, for every
amino acid at once, so W is ranked against the other 19 rather than inspected alone.  It runs
through PredictorProxy (CLAUDE.md constraint 1) and scoring.py (constraint 2), against a COPY
of the shared cache, and asserts 0 forwards: it is an audit of existing numbers, not new GPU
work.

WHAT IT IS NOT
--------------
Nothing here is evidence about real hemolysis.  Tryptophan is a membrane-partitioning residue
and Trp-rich peptides are generally reported as MORE haemolytic, so a predicted hemolysis
DROP on W substitutions would be a flag on the predictor, not a design finding.  Settling
that needs the literature and wet-lab measurement, neither of which is in this repository.

Usage (repository root, AGENTP_HARNESS_CONFIG and AGENTP_RELEASED_DIR set):

    python -m experiments.feedback_refine.analysis_residue_effect \
        --source-run experiments/feedback_refine/runs/feedback_luna_pilot20_s0 \
        --out experiments/feedback_refine/analysis/residue_effect_pilot20.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AA = "ACDEFGHIKLMNPQRSTVWY"
SHARED_CACHE = ROOT / "experiments" / "cache" / "predictions_released.sqlite"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-run", required=True, type=Path,
                    help="a completed run whose results.json supplies seq_id -> start_seq")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--released-dir", default=None)
    a = ap.parse_args(argv)

    from experiments.harness import scoring
    from experiments.harness.budget import Budget
    from experiments.harness.predictors import PROPERTIES, PredictorProxy

    rows = json.loads((a.source_run / "results.json").read_text(encoding="utf-8"))["rows"]
    starts = {r["seq_id"]: r["start_seq"] for r in rows}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    work = a.out.parent / "predictions_readonly_copy.sqlite"
    shutil.copyfile(SHARED_CACHE, work)
    budget = Budget()
    proxy = PredictorProxy(budget, work, predictor="released", released_dir=a.released_dir)

    # per target residue: one record per (start, position) substitution to that residue
    acc = {aa: {"n": 0, "d_hem": 0.0, "d_sol": 0.0, "d_nf": 0.0, "d_S": 0.0,
                "n_feasible": 0, "n_hem_down": 0} for aa in AA}
    per_start = {}
    try:
        budget.start()
        for seq_id, start in sorted(starts.items()):
            cand = {aa: [] for aa in AA}
            for i, cur in enumerate(start):
                for aa in AA:
                    if aa != cur:
                        cand[aa].append(start[:i] + aa + start[i + 1:])
            flat = [s for v in cand.values() for s in v]
            sc = proxy.predict(flat + [start], PROPERTIES)
            base = scoring.score_record(sc[start])
            local = {}
            for aa in AA:
                recs = []
                for s in cand[aa]:
                    r = scoring.score_record(sc[s])
                    recs.append(r)
                    acc[aa]["n"] += 1
                    acc[aa]["d_hem"] += r["hemolysis"] - base["hemolysis"]
                    acc[aa]["d_sol"] += r["solubility"] - base["solubility"]
                    acc[aa]["d_nf"] += r["nonfouling"] - base["nonfouling"]
                    acc[aa]["d_S"] += r["S"] - base["S"]
                    acc[aa]["n_hem_down"] += r["hemolysis"] < base["hemolysis"]
                    acc[aa]["n_feasible"] += scoring.is_feasible(
                        r["solubility"], r["nonfouling"], r["hemolysis"])
                if recs:
                    local[aa] = {
                        "n": len(recs),
                        "mean_d_hem": sum(r["hemolysis"] - base["hemolysis"] for r in recs) / len(recs),
                        "n_feasible": sum(scoring.is_feasible(r["solubility"], r["nonfouling"],
                                                              r["hemolysis"]) for r in recs),
                    }
            per_start[seq_id] = {"start_seq": start, "start_scores": base, "by_residue": local}
        budget.stop()
    finally:
        proxy.close()
    if budget.predictor_calls:
        print(f"STOP: {budget.predictor_calls} forwards; this audit must be cache-only",
              file=sys.stderr)
        return 2

    table = []
    for aa in AA:
        v = acc[aa]
        if not v["n"]:
            continue
        table.append({
            "residue": aa, "n_substitutions": v["n"],
            "mean_delta_hemolysis": v["d_hem"] / v["n"],
            "mean_delta_solubility": v["d_sol"] / v["n"],
            "mean_delta_nonfouling": v["d_nf"] / v["n"],
            "mean_delta_S": v["d_S"] / v["n"],
            "fraction_hemolysis_down": v["n_hem_down"] / v["n"],
            "fraction_feasible": v["n_feasible"] / v["n"],
        })
    by_hem = sorted(table, key=lambda r: r["mean_delta_hemolysis"])
    by_feas = sorted(table, key=lambda r: -r["fraction_feasible"])
    rank_hem = {r["residue"]: i + 1 for i, r in enumerate(by_hem)}
    rank_feas = {r["residue"]: i + 1 for i, r in enumerate(by_feas)}

    out = {
        "analysis": "per_residue_single_substitution_effect_released_predictor",
        "source_run": str(a.source_run),
        "n_starts": len(starts),
        "predictor": scoring.PREDICTOR,
        "hemolysis_scale": scoring.HEMOLYSIS_SCALE,
        "thresholds": {"sol_min": scoring.SOL_MIN, "nf_min": scoring.NF_MIN,
                       "hem_max": scoring.HEM_MAX},
        "model_versions": dict(proxy.model_versions),
        "forwards": budget.predictor_calls,
        "cache_hits": budget.cache_hits,
        "residue_table": table,
        "rank_by_mean_delta_hemolysis_ascending": rank_hem,
        "rank_by_fraction_feasible_descending": rank_feas,
        "W": {"mean_delta_hemolysis": next(r["mean_delta_hemolysis"] for r in table if r["residue"] == "W"),
              "fraction_feasible": next(r["fraction_feasible"] for r in table if r["residue"] == "W"),
              "rank_by_hemolysis_drop": rank_hem["W"],
              "rank_by_fraction_feasible": rank_feas["W"],
              "of_n_residues": len(table)},
        "per_start": per_start,
        "caveats": [
            "These are PREDICTED values from the released PeptideBERT checkpoints, on the "
            "0-1 output scale, with no calibration and no experimental validation.",
            "Tryptophan is a membrane-partitioning residue and Trp-rich peptides are widely "
            "reported as MORE haemolytic. A predicted hemolysis drop for W would therefore be "
            "a flag on the predictor, not a design finding, and must not be reported as one.",
            "A prompt nudge toward a residue the predictor already favours produces a better "
            "predicted score by construction. Any W-reminder arm's outcome has to be read "
            "against this table, not on its own.",
        ],
    }
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print("=" * 78)
    print(f"{len(starts)} starts, {sum(r['n_substitutions'] for r in table)} single "
          f"substitutions, {budget.predictor_calls} forwards / {budget.cache_hits} cache hits")
    print(f"predictor {scoring.PREDICTOR} / scale {scoring.HEMOLYSIS_SCALE}")
    print()
    print("target residue, sorted by mean predicted hemolysis change (most negative first):")
    print(f"  {'aa':2} {'n':>4} {'mean dhem':>10} {'hem down':>9} {'mean dS':>8} {'feasible':>9}")
    for r in by_hem:
        mark = "  <== nudged residue" if r["residue"] == "W" else ""
        print(f"  {r['residue']:2} {r['n_substitutions']:>4} {r['mean_delta_hemolysis']:>+10.4f} "
              f"{r['fraction_hemolysis_down']:>8.0%} {r['mean_delta_S']:>+8.4f} "
              f"{r['fraction_feasible']:>8.1%}{mark}")
    print()
    w = out["W"]
    print(f"W ranks {w['rank_by_hemolysis_drop']}/{w['of_n_residues']} by predicted hemolysis "
          f"drop and {w['rank_by_fraction_feasible']}/{w['of_n_residues']} by fraction of "
          f"substitutions that reach feasibility.")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
