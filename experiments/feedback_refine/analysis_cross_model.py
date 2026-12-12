"""Cross-model analysis for T12 (EXPERIMENTS E3): the same four analyses on both arms.

Run from the repo root with AGENTP_HARNESS_CONFIG set, e.g.

    AGENTP_HARNESS_CONFIG=experiments/config/harness_released.toml \
    .venv/Scripts/python.exe <this file> --out <json>

Every number for BOTH arms comes out of this one file, so the arms cannot differ in how
they were measured.  The luna column is RECOMPUTED here rather than copied from the
previous round's notes; where a recomputed value disagrees with the quoted one, the
disagreement is printed and is a finding, not something to tune away.

Definitions, stated once:

first proposal   the round-1 candidate that was actually evaluated (trace event
                 `propose` with round == 1).  Proposal attempts rejected before
                 evaluation (invalid JSON, revisited sequence) are NOT first proposals;
                 they are counted separately as parse/revisit failures.
feasible         scoring.is_feasible on the released predictor + prob scale, i.e. the
                 same function the loop used.
base rate        pooled feasible fraction over the full single-substitution
                 neighbourhood of all 73 starts (the enumeration run).
"""
from __future__ import annotations

import argparse
import json

from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEIGH = ROOT / "experiments/runs/v1_neighbourhoods_73__20261127T041737Z/neighbours.jsonl"
FB = ROOT / "experiments/feedback_refine/runs"
STARTS = ROOT / "data/starts_v1_73.json"

LUNA = [f"fb_v1_73_s{s}" for s in range(3)]
CLAUDE = [f"fb_claude_v1_73_s{s}" for s in range(3)]
RANDOM = [f"rc_v1_73_s{s}" for s in range(10)]

# What the previous round reported for the luna arm; used only to flag disagreement.
QUOTED = {"first_feasible": [56, 56, 55], "base": 0.208, "residue_only": 0.340,
          "site_only": 0.511, "actual": 0.767, "w_hits": (30, 32),
          "introduced": {"E": 42, "D": 27, "S": 25, "K": 1, "Q": 1},
          "random_feasible": [45, 45, 52, 56, 55, 48, 47, 50, 51, 50]}


def feasible_fn():
    from experiments.harness import scoring
    return lambda sc: scoring.is_feasible(sc["solubility"], sc["nonfouling"], sc["hemolysis"])


def load_neighbours():
    """{seq_id: [rows]} for the full enumerated neighbourhood."""
    by_start: dict[str, list[dict]] = {}
    for line in NEIGH.open(encoding="utf-8"):
        r = json.loads(line)
        by_start.setdefault(r["seq_id"], []).append(r)
    return by_start


def first_proposals(run_dir: Path, is_feasible):
    """{seq_id: {position, from, to, candidate, feasible}} for the round-1 candidate."""
    prop: dict[str, dict] = {}
    for line in (run_dir / "trace.jsonl").open(encoding="utf-8"):
        t = json.loads(line)
        if t["round"] != 1:
            continue
        sid = t["seq_id"]
        if t["event"] == "propose" and sid not in prop:
            e = t["edit"] or {}
            prop[sid] = {"position": e.get("position"), "from": e.get("from"),
                         "to": e.get("to"), "candidate": t["candidate_seq"], "feasible": None}
        elif t["event"] == "evaluate" and sid in prop and prop[sid]["feasible"] is None \
                and t["candidate_seq"] == prop[sid]["candidate"]:
            prop[sid]["feasible"] = bool(is_feasible(t["scores"]))
    return prop


def usage_of(run_dir: Path):
    """Per-call API facts: stop reasons, token columns, hidden-reasoning tokens, served ids."""
    stop = Counter()
    served = Counter()
    prompt = completion = cached = hidden = 0
    n = 0
    vendor = None
    for line in (run_dir / "llm_responses.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        raw = r["raw"]
        n += 1
        served[raw.get("model")] += 1
        prompt += int(r["prompt_tokens"] or 0)
        completion += int(r["completion_tokens"] or 0)
        cached += int(r["cached_tokens"] or 0)
        u = raw.get("usage") or {}
        if "choices" in raw:                                  # OpenAI payload
            vendor = "openai"
            stop[(raw["choices"][0] or {}).get("finish_reason")] += 1
            hidden += int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        else:                                                 # Anthropic payload
            vendor = "anthropic"
            stop[raw.get("stop_reason")] += 1
            hidden += int((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
    return {"vendor": vendor, "calls": n, "stop_reasons": dict(stop), "served": dict(served),
            "prompt_tokens": prompt, "completion_tokens": completion,
            "cached_tokens": cached, "hidden_reasoning_tokens": hidden,
            "max_tokens_hits": stop.get("max_tokens", 0) + stop.get("length", 0)}


def events_of(run_dir: Path):
    """Parse failures and revisits, as the loop recorded them (no retry logic added)."""
    parse_fail = revisit = 0
    p = run_dir / "agent_events.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            e = json.loads(line)
            if e.get("event") == "proposal_retry":
                if e.get("reason") == "invalid":
                    parse_fail += 1
                elif e.get("reason") == "revisited":
                    revisit += 1
    return {"parse_failures": parse_fail, "revisits": revisit}


def seed_record(name: str, is_feasible):
    d = FB / name
    res = json.loads((d / "results.json").read_text(encoding="utf-8"))
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    rows = res["rows"]
    rec = {
        "run": name, "n_starts": len(rows),
        "final_feasible": sum(r["final_feasible"] for r in rows),
        "sum_k_i": sum(r["n_candidates"] for r in rows),
        "rounds_total": sum(r["rounds"] for r in rows),
        "loop_stop_reasons": dict(Counter(r["stop_reason"] for r in rows)),
        "predictor_calls": man["predictor_calls"], "cache_hits": man["cache_hits"],
        "llm_calls": man["llm_calls"], "wall_clock_s": man["wall_clock_s"],
        "seed": man["seed"], "git_sha": man["git_sha"][:10], "git_dirty": man["git_dirty"],
        "agent_config_sha256": man["config"]["agent_config_sha256"][:16],
        "harness_config_sha256": man["config"]["harness_config_sha256"],
        "method_source_sha256": man["config"]["method_source_sha256"][:16],
        "starts_file_sha256": (man["config"].get("starts_file_sha256") or "")[:16],
        "model_requested": man["model_versions"].get("inner_llm_requested"),
        "model_served_manifest": man["model_versions"].get("inner_llm_served"),
        "temperature_record": {k: man["config"]["provider"].get(k) for k in
                               ("temperature", "temperature_sent", "temperature_effective",
                                "temperature_reason")},
        "checkpoint_sha256": man["extra"]["checkpoint_sha256"],
    }
    if (d / "llm_responses.jsonl").exists():
        rec.update(usage_of(d))
    rec.update(events_of(d))
    fp = first_proposals(d, is_feasible)
    rec["first_proposals"] = len(fp)
    rec["first_feasible"] = sum(1 for v in fp.values() if v["feasible"])
    rec["_fp"] = fp
    return rec


def counterfactuals(fp: dict, by_start: dict):
    """base / model-residue + random site / model-site + random residue / actual.

    Both counterfactuals are means over starts of a within-start feasible fraction, so a
    start counts once regardless of its length -- the same weighting the actual rate has.
    """
    allrows = [r for rows in by_start.values() for r in rows]
    base = sum(r["feasible"] for r in allrows) / len(allrows)
    res_only, site_only, n_res, n_site = [], [], 0, 0
    for sid, v in fp.items():
        rows = by_start.get(sid, [])
        same_aa = [r for r in rows if r["to"] == v["to"]]
        if same_aa:
            res_only.append(sum(r["feasible"] for r in same_aa) / len(same_aa))
            n_res += 1
        same_pos = [r for r in rows if r["position"] == v["position"]]
        if same_pos:
            site_only.append(sum(r["feasible"] for r in same_pos) / len(same_pos))
            n_site += 1
    actual = sum(1 for v in fp.values() if v["feasible"]) / len(fp)
    return {"base": base, "residue_only": sum(res_only) / len(res_only),
            "site_only": sum(site_only) / len(site_only), "actual": actual,
            "n_starts_residue_only": n_res, "n_starts_site_only": n_site,
            "n_neighbours_pooled": len(allrows)}


def all_proposal_edits(run_dir: Path):
    """Every evaluated proposal's edit, not only the round-1 one.

    This is the population the luna round's 3c distributions were taken over (its seed-0
    counts sum to 96 = that run's sum k_i, not to 73), so the arms are compared on the
    same population.
    """
    out = []
    for line in (run_dir / "trace.jsonl").open(encoding="utf-8"):
        t = json.loads(line)
        if t["event"] == "propose" and t.get("edit"):
            out.append(t["edit"])
    return out


def distributions(fp: dict, starts: dict, edits: list):
    def counts(seq_of):
        return dict(Counter(seq_of).most_common())

    w_starts = [sid for sid, seq in starts.items() if "W" in seq]
    w_hit = sum(1 for sid in w_starts if sid in fp and fp[sid]["from"] == "W")
    return {
        # primary: over ALL evaluated proposals (matches the luna round's population)
        "n_proposals": len(edits),
        "introduced": counts(e["to"] for e in edits),
        "removed": counts(e["from"] for e in edits),
        "positions": dict(sorted(Counter(e["position"] for e in edits).items())),
        # secondary: the same three over first proposals only
        "first_introduced": counts(v["to"] for v in fp.values()),
        "first_removed": counts(v["from"] for v in fp.values()),
        "first_positions": dict(sorted(Counter(v["position"] for v in fp.values()).items())),
        # reported separately, as asked: W-targeting among FIRST proposals
        "first_proposals_removing_W": sum(1 for v in fp.values() if v["from"] == "W"),
        "W_containing_starts": len(w_starts), "W_starts_hit": w_hit}


def mcnemar(a: dict, b: dict):
    """Exact two-sided McNemar on paired per-start booleans. Returns (b01, b10, p)."""
    from scipy.stats import binomtest
    keys = sorted(set(a) & set(b))
    n01 = sum(1 for k in keys if not a[k] and b[k])
    n10 = sum(1 for k in keys if a[k] and not b[k])
    if n01 + n10 == 0:
        return n01, n10, 1.0, len(keys)
    p = binomtest(n10, n01 + n10, 0.5, alternative="two-sided").pvalue
    return n01, n10, float(p), len(keys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="luna,claude")
    a = ap.parse_args()

    is_feasible = feasible_fn()
    starts = {s["seq_id"]: s["sequence"] for s in
              json.loads(STARTS.read_text(encoding="utf-8"))["starts"]}
    by_start = load_neighbours()

    out = {"starts": len(starts), "arms": {}, "random": {}, "quoted_luna": QUOTED}

    # random arm: per-start final feasibility, ten seeds
    rnd = {}
    for name in RANDOM:
        rows = json.loads((FB / name / "results.json").read_text(encoding="utf-8"))["rows"]
        rnd[name] = {r["seq_id"]: bool(r["final_feasible"]) for r in rows}
        out["random"][name] = sum(rnd[name].values())

    wanted = {"luna": LUNA, "claude": CLAUDE}
    for arm in a.arms.split(","):
        runs = [r for r in wanted[arm] if (FB / r / "results.json").exists()]
        out["arms"][arm] = {"runs": [], "missing": [r for r in wanted[arm] if r not in runs]}
        for name in runs:
            rec = seed_record(name, is_feasible)
            fp = rec.pop("_fp")
            rec["counterfactual"] = counterfactuals(fp, by_start)
            rec["distributions"] = distributions(fp, starts, all_proposal_edits(FB / name))
            rec["_fp_sites"] = {k: (v["position"], v["from"], v["to"]) for k, v in fp.items()}
            rec["_final"] = {r["seq_id"]: bool(r["final_feasible"]) for r in
                             json.loads((FB / name / "results.json").read_text(
                                 encoding="utf-8"))["rows"]}
            out["arms"][arm]["runs"].append(rec)

    # McNemar, three pairing schemes, for every arm present
    for arm, blk in out["arms"].items():
        if not blk["runs"]:
            continue
        tests = {}
        # (i) consensus: the random arm's per-start outcome is its majority over 10 seeds
        cons = {k: sum(rnd[n][k] for n in RANDOM) >= 6 for k in starts}
        tests["consensus"] = {}
        for rec in blk["runs"]:
            n01, n10, p, npair = mcnemar(cons, rec["_final"])
            tests["consensus"][rec["run"]] = {"random_only": n01, "llm_only": n10,
                                              "p": p, "pairs": npair}
        # (ii) seed-index pairing: LLM seed s against random seed s
        tests["seed_index"] = {}
        for rec in blk["runs"]:
            s = rec["seed"]
            if f"rc_v1_73_s{s}" in rnd:
                n01, n10, p, npair = mcnemar(rnd[f"rc_v1_73_s{s}"], rec["_final"])
                tests["seed_index"][f"{rec['run']} vs rc_v1_73_s{s}"] = {
                    "random_only": n01, "llm_only": n10, "p": p, "pairs": npair}
        # (iii) all pairs: every LLM seed against every random seed, report the range
        allp = []
        for rec in blk["runs"]:
            for name in RANDOM:
                n01, n10, p, _ = mcnemar(rnd[name], rec["_final"])
                allp.append({"pair": f"{rec['run']} vs {name}", "random_only": n01,
                             "llm_only": n10, "p": p})
        tests["all_pairs"] = {"n_tests": len(allp),
                              "p_min": min(x["p"] for x in allp),
                              "p_max": max(x["p"] for x in allp),
                              "all": allp}
        blk["mcnemar"] = tests

    # cross-arm agreement on the SAME peptide's first proposal (site vs residue, separately)
    if out["arms"].get("luna", {}).get("runs") and out["arms"].get("claude", {}).get("runs"):
        agree = {}
        lun = {r["seed"]: r["_fp_sites"] for r in out["arms"]["luna"]["runs"]}
        cla = {r["seed"]: r["_fp_sites"] for r in out["arms"]["claude"]["runs"]}
        for s in sorted(set(lun) & set(cla)):
            keys = sorted(set(lun[s]) & set(cla[s]))
            same_site = sum(1 for k in keys if lun[s][k][0] == cla[s][k][0])
            same_from = sum(1 for k in keys if lun[s][k][1] == cla[s][k][1])
            same_to = sum(1 for k in keys if lun[s][k][2] == cla[s][k][2])
            both = sum(1 for k in keys if lun[s][k][:2] == cla[s][k][:2])
            agree[f"seed{s}"] = {"pairs": len(keys), "same_site": same_site,
                                 "same_replaced_residue": same_from,
                                 "same_introduced_residue": same_to,
                                 "same_site_and_replaced": both}
        out["cross_arm_first_proposal_agreement"] = agree

    for blk in out["arms"].values():
        for rec in blk["runs"]:
            rec.pop("_fp_sites", None)
            rec.pop("_final", None)
    Path(a.out).write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=2)[:1200])
    for arm, blk in out["arms"].items():
        for rec in blk["runs"]:
            print(f"\n== {rec['run']}  seed={rec['seed']}  vendor={rec.get('vendor')}")
            print(f"   final_feasible {rec['final_feasible']}/{rec['n_starts']}  "
                  f"first_feasible {rec['first_feasible']}/{rec['first_proposals']}  "
                  f"sum_k_i {rec['sum_k_i']}  llm_calls {rec['llm_calls']}  "
                  f"pred_calls {rec['predictor_calls']} (cache_hits {rec['cache_hits']})")
            print(f"   tokens prompt {rec.get('prompt_tokens')} completion "
                  f"{rec.get('completion_tokens')} cached {rec.get('cached_tokens')} "
                  f"hidden_reasoning {rec.get('hidden_reasoning_tokens')}")
            print(f"   api stop {rec.get('stop_reasons')}  max_tokens_hits "
                  f"{rec.get('max_tokens_hits')}  parse_failures {rec['parse_failures']}  "
                  f"revisits {rec['revisits']}")
            print(f"   served {rec.get('served')}  wall {rec['wall_clock_s']:.1f}s")
            print(f"   counterfactual {rec['counterfactual']}")
            print(f"   loop stops {rec['loop_stop_reasons']}")
            print(f"   dist {rec['distributions']}")
    print("\n== agreement", json.dumps(out.get("cross_arm_first_proposal_agreement"), indent=2))
    print("\n== mcnemar")
    for arm, blk in out["arms"].items():
        if "mcnemar" in blk:
            m = dict(blk["mcnemar"])
            m["all_pairs"] = {k: v for k, v in m["all_pairs"].items() if k != "all"}
            print(arm, json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
