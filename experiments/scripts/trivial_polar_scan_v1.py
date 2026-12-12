"""Preregistered all-residue homopolymer and fixed-substitution controls.

No LLM/provider. Uses PredictorProxy with independent cold caches per run, and
reuses loaded predictor objects only. Scoring is batched across active starts;
candidate budgets and immediate stopping are enforced independently per start.
The preregistration must already be committed before any study scoring.
"""
import argparse
import hashlib
import json
import random
import subprocess
from dataclasses import replace
from pathlib import Path

from experiments.feedback_refine.optimizer import accept_candidate, choose_target, feasible
from experiments.harness import scoring
from experiments.harness.budget import Budget
from experiments.harness.manifest import write_manifest
from experiments.harness.optimizers import agent as baseline
from experiments.harness.optimizers.agent import as_trace_edit, diff_edit
from experiments.harness.predictors import PROPERTIES, PredictorProxy
from experiments.harness.trace import TraceWriter

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments/feedback_refine/runs"
STARTS = ROOT / "data/starts_v1_73.json"
PREREG = ROOT / "results/derived/trivial_polar_v1_preregistration.json"
AA = "ACDEFGHIKLMNPQRSTVWY"
LENGTHS = (4, 5, 6, 7, 8, 9, 11)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def margin(s):
    return min(s["nonfouling"] - scoring.NF_MIN, s["solubility"] - scoring.SOL_MIN,
               scoring.HEM_MAX - s["hemolysis"])


def rng(seed, sid, aa):
    payload = f"trivial_polar_v1|{seed}|{sid}|{aa}".encode()
    return random.Random(int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little"))


def check_preflight(seed):
    raw = subprocess.check_output(["git", "show", "HEAD:results/derived/trivial_polar_v1_preregistration.json"], cwd=ROOT)
    assert PREREG.read_bytes() == raw
    assert subprocess.run(["git", "merge-base", "--is-ancestor", "43ba0ad", "HEAD"], cwd=ROOT).returncode == 0
    p = json.loads(raw); assert p["lengths"] == list(LENGTHS) and p["residues"] == AA
    assert p["benchmark"]["mean_recovered_out_of_73"] == 49.9
    assert scoring.SOL_MIN == scoring.NF_MIN == scoring.HEM_MAX == .5
    cfg = replace(baseline.load_agent_config("experiments/config/agent_conservative.toml"), seed=seed)
    baseline.assert_harness_config_active(cfg)
    ref = json.loads((RUNS / f"rc_v1_73_s{seed}" / "manifest.json").read_text(encoding="utf-8"))
    assert sha(STARTS) == p["inputs_sha256"]["data/starts_v1_73.json"] == ref["config"]["starts_file_sha256"]
    assert cfg.harness.file_sha256 == p["inputs_sha256"]["experiments/config/harness_released.toml"]
    assert baseline.checkpoint_hashes(cfg) == ref["extra"]["checkpoint_sha256"]
    starts = json.loads(STARTS.read_text(encoding="utf-8"))["starts"]
    assert len(starts) == 73 and sorted({len(s["sequence"]) for s in starts}) == list(LENGTHS)
    return cfg, starts


def score_many(proxy, seqs):
    predictions = proxy.predict(seqs, PROPERTIES)
    return {seq: scoring.score_record(predictions[seq]) for seq in seqs}


def make_proxy(cfg, folder, backend):
    budget = Budget(predictor_limit=cfg.predictor_limit)
    proxy = PredictorProxy(budget, folder / "predictions.sqlite", predictor=cfg.harness.scoring.predictor,
                           backend=backend)
    return budget, proxy


def save_run(folder, cfg, budget, proxy, name, summary, config, det):
    assert budget.llm_calls == 0
    (folder / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    conf = cfg.manifest_dict()
    conf.update({"method": "trivial_residue_control", "starts_file_sha256": sha(STARTS),
                 "preregistration_sha256": sha(PREREG), "method_source_sha256": sha(Path(__file__)),
                 "feedback_method_source_sha256": sha(ROOT / "experiments/feedback_refine/optimizer.py"),
                 "determinism": det, **config})
    write_manifest(folder, exp_id=name, config=conf, seed=cfg.seed, budget=budget,
                   model_versions={"inner_llm_requested": None, "inner_llm_served": None, **proxy.model_versions},
                   repo=ROOT, extra={"summary": summary, "checkpoint_sha256": baseline.checkpoint_hashes(cfg)})


def homopolymers(backend=None):
    cfg, _ = check_preflight(0); name = "trivial_homopolymers_v1"
    folder = RUNS / name; folder.mkdir(parents=True, exist_ok=False)
    det = baseline.install_determinism(0); budget, proxy = make_proxy(cfg, folder, backend)
    try:
        seqs = [aa * length for length in LENGTHS for aa in AA]
        assert len(seqs) == len(set(seqs)) == 140
        budget.start(); scored = score_many(proxy, seqs); budget.stop()
        rows = [{"residue": seq[0], "length": len(seq), "sequence": seq, "scores": scored[seq],
                 "feasible": feasible(scored[seq]), "margin": margin(scored[seq])} for seq in seqs]
        assert budget.predictor_calls > 0 and budget.llm_calls == 0
        summary = {"exp_id": name, "method": "homopolymers", "rows": rows}
        save_run(folder, cfg, budget, proxy, name, summary,
                 {"control": "homopolymers", "n_sequences": 140, "batch_scoring": True,
                  "backend_model_reused": backend is not None}, det)
        print(f"PASS {name}: 140 sequences; feasible={sum(x['feasible'] for x in rows)}; "
              f"forwards={budget.predictor_calls}; hits={budget.cache_hits}; llm=0", flush=True)
        return proxy._backend
    finally:
        proxy.close()


def fixed(aa, order, seed, backend=None):
    assert aa in AA and order in ("left_to_right", "uniform_random") and 0 <= seed < 10
    if order == "left_to_right": assert seed == 0
    cfg, starts = check_preflight(seed)
    name = f"trivial_fixed_{order}_{aa}_s{seed}"
    folder = RUNS / name; folder.mkdir(parents=True, exist_ok=False)
    det = baseline.install_determinism(seed); budget, proxy = make_proxy(cfg, folder, backend)
    try:
        budget.start()
        initial = score_many(proxy, [s["sequence"] for s in starts])
        initial_forwards, initial_hits = budget.predictor_calls, budget.cache_hits
        states = []
        max_start_delta = 0.0
        for s in starts:
            sid, seq = s["seq_id"], s["sequence"]; scores = initial[seq]
            max_start_delta = max(max_start_delta, *(abs(scores[p] - s[p]) for p in PROPERTIES))
            assert not feasible(scores), (sid, "start unexpectedly feasible")
            positions = [i for i, char in enumerate(seq) if char != aa]
            if order == "uniform_random": rng(seed, sid, aa).shuffle(positions)
            states.append({"seq_id": sid, "start_seq": seq, "sequence": seq, "start_scores": scores,
                           "scores": scores, "positions": positions, "index": 0, "seen": {seq},
                           "n_candidates": 0, "plateau": 0, "stop_reason": None, "history": []})
        assert max_start_delta < 1e-5, max_start_delta
        with TraceWriter(folder / "trace.jsonl", name, budget) as trace:
            for st in states:
                trace.write(seq_id=st["seq_id"], round=0, step=0, event="evaluate", candidate_seq=st["sequence"],
                            properties_evaluated=PROPERTIES, scores=st["scores"])
            while any(st["stop_reason"] is None for st in states):
                pending = []
                for st in states:
                    if st["stop_reason"] is not None: continue
                    if st["index"] >= len(st["positions"]):
                        st["stop_reason"] = "positions_exhausted"; continue
                    pos = st["positions"][st["index"]]; st["index"] += 1
                    seq = st["sequence"]; assert seq[pos] != aa
                    child = seq[:pos] + aa + seq[pos + 1:]
                    assert child not in st["seen"]; st["seen"].add(child)
                    measured = diff_edit(seq, child); assert measured["edit_class"] == "substitution"
                    edit = as_trace_edit(measured); step = st["n_candidates"] + 1
                    target = choose_target(st["scores"], cfg.harness.scoring)
                    trace.write(seq_id=st["seq_id"], round=step, step=step, event="propose", parent_seq=seq,
                                candidate_seq=child, edit=edit)
                    pending.append((st, seq, child, edit, target, step))
                if not pending: continue
                predictions = score_many(proxy, [x[2] for x in pending])
                for st, parent, child, edit, target, step in pending:
                    candidate = predictions[child]; st["n_candidates"] = step
                    trace.write(seq_id=st["seq_id"], round=step, step=step, event="evaluate", parent_seq=parent,
                                candidate_seq=child, edit=edit, properties_evaluated=PROPERTIES, scores=candidate)
                    ok, reason = accept_candidate(st["scores"], candidate, target)
                    trace.write(seq_id=st["seq_id"], round=step, step=step, event="accept" if ok else "reject",
                                parent_seq=parent, candidate_seq=child, edit=edit,
                                properties_evaluated=PROPERTIES, scores=candidate, accept_reason=reason)
                    st["history"].append({"parent": parent, "candidate": child, "position": edit["position"],
                                          "target": target, "scores": candidate, "accepted": ok, "reason": reason})
                    if ok: st["sequence"], st["scores"], st["plateau"] = child, candidate, 0
                    else: st["plateau"] += 1
                    if feasible(st["scores"]): st["stop_reason"] = "feasible"
                    elif step >= 5: st["stop_reason"] = "rounds_exhausted"
                    elif st["plateau"] >= 3: st["stop_reason"] = "no_acceptable_progress"
            for st in states:
                trace.write(seq_id=st["seq_id"], round=st["n_candidates"], step=st["n_candidates"], event="stop",
                            candidate_seq=st["sequence"], properties_evaluated=PROPERTIES, scores=st["scores"],
                            stop_reason=st["stop_reason"])
        budget.stop()
        rows = [{"seq_id": s["seq_id"], "start_seq": s["start_seq"], "final_seq": s["sequence"],
                 "start_scores": s["start_scores"], "final_scores": s["scores"], "final_feasible": feasible(s["scores"]),
                 "start_margin": margin(s["start_scores"]), "final_margin": margin(s["scores"]),
                 "n_candidates": s["n_candidates"], "stop_reason": s["stop_reason"],
                 "positions": s["positions"], "history": s["history"]} for s in states]
        assert len(rows) == 73 and max(x["n_candidates"] for x in rows) <= 5 and budget.llm_calls == 0
        summary = {"exp_id": name, "method": "fixed_residue", "rows": rows}
        config = {"control": "fixed_residue", "residue": aa, "position_order": order,
                  "random_seed": seed if order == "uniform_random" else None, "cap": 5,
                  "no_progress_patience": 3, "exclude_identity": True, "batch_scoring": True,
                  "backend_model_reused": backend is not None, "max_start_score_abs_delta_vs_committed": max_start_delta,
                  "initial_predictor_forwards": initial_forwards, "initial_cache_hits": initial_hits,
                  "candidate_predictor_forwards": budget.predictor_calls - initial_forwards,
                  "candidate_cache_hits": budget.cache_hits - initial_hits}
        save_run(folder, cfg, budget, proxy, name, summary, config, det)
        print(f"PASS {name}: feasible={sum(x['final_feasible'] for x in rows)}; candidates={sum(x['n_candidates'] for x in rows)}; "
              f"forwards={budget.predictor_calls}; hits={budget.cache_hits}; max_start_delta={max_start_delta:.3g}; llm=0", flush=True)
        return proxy._backend
    finally:
        proxy.close()


def verify_existing(name):
    p = RUNS / name / "manifest.json"
    if not p.exists(): return False
    m = json.loads(p.read_text(encoding="utf-8"))
    assert m["config"]["preregistration_sha256"] == sha(PREREG)
    assert m["config"]["method_source_sha256"] == sha(Path(__file__))
    assert m["llm_calls"] == 0
    print("Verified completed pilot " + name, flush=True)
    return True


def main():
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilots", action="store_true"); g.add_argument("--remaining", action="store_true")
    args = p.parse_args(); backend = None
    if args.pilots:
        backend = homopolymers(backend)
        backend = fixed("S", "left_to_right", 0, backend)
        fixed("P", "uniform_random", 0, backend)
        return
    if not verify_existing("trivial_homopolymers_v1"): backend = homopolymers(backend)
    for aa in AA:
        name = f"trivial_fixed_left_to_right_{aa}_s0"
        if not verify_existing(name): backend = fixed(aa, "left_to_right", 0, backend)
    for aa in AA:
        for seed in range(10):
            name = f"trivial_fixed_uniform_random_{aa}_s{seed}"
            if not verify_existing(name): backend = fixed(aa, "uniform_random", seed, backend)


if __name__ == "__main__": main()
