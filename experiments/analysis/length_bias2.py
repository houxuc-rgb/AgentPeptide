"""Follow-ups: (a) is t a monotone difficulty knob, (b) is insertion rescue
residue-specific (chemistry) or position/identity-agnostic (length artifact)."""
import json, collections, os, statistics

ROOT = r"D:\revision\Documents\Agent_prop_integration"
SUB = os.path.join(ROOT, "experiments/runs/v1_neighbourhoods_73__20261127T041737Z/neighbours.jsonl")
AGG = os.path.join(ROOT, "experiments/runs/v1_aggressive_space_73__20261127T171402Z/edits.jsonl")
GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

rows, seen, start_scores = [], set(), {}
for line in open(SUB):
    d = json.loads(line)
    k = (d["seq_id"], d["neighbour"], "substitution")
    if k in seen:
        continue
    seen.add(k)
    rows.append({"seq_id": d["seq_id"], "cand": d["neighbour"], "edit_type": "substitution",
                 "to": d["to"], "pos": d["position"], "solubility": d["solubility"],
                 "nonfouling": d["nonfouling"], "hemolysis": d["hemolysis"],
                 "len_after": len(d["neighbour"])})
    start_scores.setdefault(d["seq_id"], {
        "start_seq": d["start_seq"],
        "solubility": d["solubility"] - d["d_solubility"],
        "nonfouling": d["nonfouling"] - d["d_nonfouling"],
        "hemolysis": d["hemolysis"] - d["d_hemolysis"]})
for line in open(AGG):
    d = json.loads(line)
    k = (d["seq_id"], d["candidate"], d["edit_type"])
    if k in seen:
        continue
    seen.add(k)
    rows.append({"seq_id": d["seq_id"], "cand": d["candidate"], "edit_type": d["edit_type"],
                 "to": d["to"], "pos": d["position"], "solubility": d["solubility"],
                 "nonfouling": d["nonfouling"], "hemolysis": d["hemolysis"],
                 "len_after": d["length_after"]})

# ---- (a) which property binds, across ALL candidates, per threshold --------
print("=== which property blocks a candidate, share of all 19,236 (per t) ===")
print("t is NOT a difficulty ramp: sol/nf need >= t, hem needs <= t, so raising t")
print("relaxes hemolysis and tightens sol/nf simultaneously.\n")
print(f"{'t':>5} {'feas':>7} {'fail_hem':>9} {'fail_nf':>8} {'fail_sol':>9}")
for t in GRID:
    fh = sum(r["hemolysis"] > t for r in rows)
    fn = sum(r["nonfouling"] < t for r in rows)
    fs = sum(r["solubility"] < t for r in rows)
    ff = sum(r["solubility"] >= t and r["nonfouling"] >= t and r["hemolysis"] <= t for r in rows)
    n = len(rows)
    print(f"{t:>5.2f} {ff/n:>7.4f} {fh/n:>9.4f} {fn/n:>8.4f} {fs/n:>9.4f}")

# ---- (b) insertion: does the inserted residue identity matter? ------------
# For each parent, compare the mean hemolysis of its insertions against the
# parent's own hemolysis. If length alone drives it, every residue helps by a
# similar amount and the spread across residues is small relative to the shift.
ins = [r for r in rows if r["edit_type"] == "insertion"]
print(f"\n=== insertion: mean d_hemolysis vs parent, by inserted residue ({len(ins)} insertions) ===")
print(f"{'aa':>3} {'n':>6} {'mean_d_hem':>11} {'mean_d_nf':>10} {'mean_d_sol':>11} {'feas_rate':>10}")
per_aa = collections.defaultdict(list)
for r in ins:
    sc = start_scores[r["seq_id"]]
    per_aa[r["to"]].append((r["hemolysis"] - sc["hemolysis"],
                            r["nonfouling"] - sc["nonfouling"],
                            r["solubility"] - sc["solubility"],
                            r["solubility"] >= .5 and r["nonfouling"] >= .5 and r["hemolysis"] <= .5))
shift = []
for aa in sorted(per_aa):
    g = per_aa[aa]
    mh = statistics.mean(x[0] for x in g)
    shift.append(mh)
    print(f"{aa:>3} {len(g):>6} {mh:>11.4f} {statistics.mean(x[1] for x in g):>10.4f} "
          f"{statistics.mean(x[2] for x in g):>11.4f} {statistics.mean(x[3] for x in g):>10.4f}")
print(f"\nacross-residue spread of mean d_hemolysis: min {min(shift):.4f}  max {max(shift):.4f}  "
      f"range {max(shift)-min(shift):.4f}")
print(f"all 20 residues lower hemolysis on average? {all(s < 0 for s in shift)}")

# substitution comparison: same statistic, for the operation that holds length
sub = [r for r in rows if r["edit_type"] == "substitution"]
sd = [r["hemolysis"] - start_scores[r["seq_id"]]["hemolysis"] for r in sub]
idl = [r["hemolysis"] - start_scores[r["seq_id"]]["hemolysis"] for r in ins]
dele = [r["hemolysis"] - start_scores[r["seq_id"]]["hemolysis"]
        for r in rows if r["edit_type"] == "deletion"]
print(f"\n=== mean d_hemolysis by operation (length held vs length changed) ===")
print(f"substitution (len +0)  n={len(sd):>6}  mean {statistics.mean(sd):>8.4f}")
print(f"insertion    (len +1)  n={len(idl):>6}  mean {statistics.mean(idl):>8.4f}")
print(f"deletion     (len -1)  n={len(dele):>6}  mean {statistics.mean(dele):>8.4f}")

# fraction of insertions that lower hemolysis at all, vs substitutions
print(f"\nshare that lower hemolysis vs parent:")
print(f"  insertion    {sum(x < 0 for x in idl)/len(idl):.4f}")
print(f"  substitution {sum(x < 0 for x in sd)/len(sd):.4f}")
print(f"  deletion     {sum(x < 0 for x in dele)/len(dele):.4f}")
