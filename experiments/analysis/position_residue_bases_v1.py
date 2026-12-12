"""Reconcile candidate- and start-weighted first-proposal counterfactuals.

Uses committed enumeration and starts plus six local first-proposal traces. No model
calls. Identity positions are included as the (infeasible) unchanged start for the
uniform-position policy, and the original valid-substitution convention is reported
separately. Local traces are identified by SHA-256 and the historical counterfactuals
and first-residue distributions are independently reproduced before reporting.
"""
import csv
import hashlib
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "results/derived"
STARTS = ROOT / "data/starts_v1_73.json"
ENUM = DERIVED / "margin_v1_enumerations.csv"
CROSS = ROOT / "experiments/feedback_refine/analysis/cross_model_v1_73.json"
RUNS = ROOT / "experiments/feedback_refine/runs"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def committed(p):
    return subprocess.check_output(["git", "show", "HEAD:" + p.relative_to(ROOT).as_posix()], cwd=ROOT)


def main():
    assert STARTS.read_bytes() == committed(STARTS) and ENUM.read_bytes() == committed(ENUM)
    starts = {s["seq_id"]: s for s in json.loads(committed(STARTS))["starts"]}
    cross = json.loads(committed(CROSS))
    groups = defaultdict(list)
    with ENUM.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["space"] == "sub":
                groups[row["seq_id"]].append(row)
    assert len(starts) == len(groups) == 73 and set(starts) == set(groups)
    assert sum(map(len, groups.values())) == 8683
    assert all(len(groups[s]) == 19 * len(starts[s]["sequence"]) for s in starts)
    assert all(s["failing"] for s in starts.values())

    def feasible(row):
        return row["stored_feasible"] == "True"

    def stats(groups_):
        assert len(groups_) == 73 and all(g for g in groups_)
        return {"pooled": sum(sum(g) for g in groups_) / sum(map(len, groups_)),
                "per_start": statistics.fmean(sum(g) / len(g) for g in groups_),
                "n_slots": sum(map(len, groups_)), "n_feasible": sum(sum(g) for g in groups_)}

    baseline = stats([[feasible(r) for r in groups[s]] for s in starts])
    p_valid = [[feasible(r) for r in groups[s] if r["to"] == "P"] for s in starts]
    p_all = [g + [False] * starts[s]["sequence"].count("P") for s, g in zip(starts, p_valid)]
    pstats = {"uniform_all_positions": stats(p_all), "valid_substitutions_only": stats(p_valid)}
    assert all(len(g) == len(starts[s]["sequence"]) for s, g in zip(starts, p_all))
    assert abs(pstats["valid_substitutions_only"]["pooled"] - 0.5406593406593406) < 1e-12
    output = {"scope": "first-proposal counterfactuals at 0.5 thresholds; no predictor or LLM calls",
              "uniform_position_note": "includes unchanged starting sequence when target residue already occupies the position; all 73 starts are infeasible",
              "inputs": {p.relative_to(ROOT).as_posix(): hashlib.sha256(committed(p)).hexdigest()
                         for p in (STARTS, ENUM, CROSS)},
              "baseline": baseline, "constant_P": pstats, "runs": {}}
    first_rows = []
    for arm in ("luna", "claude"):
        for item in cross["arms"][arm]["runs"]:
            name = item["run"]
            path = RUNS / name / "trace.jsonl"
            proposals = {}
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    ev = json.loads(line)
                    if ev["event"] == "propose" and ev["round"] == 1:
                        proposals.setdefault(ev["seq_id"], ev)
            assert set(proposals) == set(starts)
            assert Counter(ev["edit"]["to"] for ev in proposals.values()) == item["distributions"]["first_introduced"]
            site, valid_residue, full_residue = [], [], []
            for sid in starts:
                edit = proposals[sid]["edit"]
                assert edit["from"] == starts[sid]["sequence"][edit["position"]]
                rows = groups[sid]
                pos = [feasible(r) for r in rows if int(r["position"]) == edit["position"]]
                aa = [feasible(r) for r in rows if r["to"] == edit["to"]]
                assert len(pos) == 19
                site.append(pos)
                valid_residue.append(aa)
                full_residue.append(aa + [False] * starts[sid]["sequence"].count(edit["to"]))
                first_rows.append([arm, item["seed"], name, sid, edit["position"], edit["from"], edit["to"]])
            s, v, u = stats(site), stats(valid_residue), stats(full_residue)
            assert abs(s["per_start"] - item["counterfactual"]["site_only"]) < 1e-12
            assert abs(v["per_start"] - item["counterfactual"]["residue_only"]) < 1e-12
            output["runs"][name] = {"arm": arm, "seed": item["seed"], "trace_sha256": digest(path),
                                    "site_random_residue": s, "residue_random_position": u,
                                    "residue_valid_substitutions_only": v,
                                    "first_introduced": item["distributions"]["first_introduced"]}
    with (DERIVED / "position_residue_bases_v1_first_edits.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "seed", "run", "seq_id", "position", "from", "to"])
        w.writerows(first_rows)
    (DERIVED / "position_residue_bases_v1_results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
