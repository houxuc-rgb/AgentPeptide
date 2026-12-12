"""SUPERSEDED (A4, 2026-11-28). Kept for provenance; do not use for new results.

    Superseded by: experiments/analysis/sweep_thresholds_c3.py

This script moves a single scalar t through all three properties at once, using
the convention ``sol >= t AND nf >= t AND hem <= t``. The paper does NOT use
that convention: it uses the PER-PROPERTY convention, in which one boundary
moves while the other two stay at 0.5. Three conventions now coexist in this
repo (``hem <= t`` here, ``hem <= 1 - t`` in
experiments/scripts/threshold_scan_two_layer.py, and the per-property one the
paper adopts) and they COINCIDE ONLY AT t = 0.50, diverging everywhere else.

Therefore: only this script's outputs at the pre-registered 0.50 boundary are
quotable. Every other grid point is an artifact of a retired convention. Its
sole remaining purpose is to document the provenance of the retired
non-monotone curve.

Nothing about what this script computes has been changed; this is a marker only.

Read-only threshold sweep over the already-enumerated v1 single-edit spaces.

Sources (read, never written):
  substitutions : runs/v1_neighbourhoods_73__20261127T041737Z/neighbours.jsonl
  ins + del     : runs/v1_aggressive_space_73__20261127T171402Z/edits.jsonl

Feasibility follows scoring.py / harness_released.toml:
    sol >= t  AND  nf >= t  AND  hem <= t
with all three thresholds moved together to t. At t=0.5 this must reproduce the
pinned numbers (19236 candidates, 4737 feasible) or the script aborts.
"""
import json, collections, os, sys

ROOT = r"D:\revision\Documents\Agent_prop_integration"
SUB = os.path.join(ROOT, "experiments/runs/v1_neighbourhoods_73__20261127T041737Z/neighbours.jsonl")
AGG = os.path.join(ROOT, "experiments/runs/v1_aggressive_space_73__20261127T171402Z/edits.jsonl")

GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def feas(r, t):
    return r["solubility"] >= t and r["nonfouling"] >= t and r["hemolysis"] <= t


# ---- load -------------------------------------------------------------------
rows = []
seen = set()
start_scores = {}

for line in open(SUB):
    d = json.loads(line)
    key = (d["seq_id"], d["neighbour"], "substitution")
    if key in seen:
        continue
    seen.add(key)
    rows.append({"seq_id": d["seq_id"], "start_seq": d["start_seq"], "cand": d["neighbour"],
                 "edit_type": "substitution", "solubility": d["solubility"],
                 "nonfouling": d["nonfouling"], "hemolysis": d["hemolysis"],
                 "len_after": len(d["neighbour"])})
    # recover the start's own scores from the stored deltas
    if d["seq_id"] not in start_scores:
        start_scores[d["seq_id"]] = {
            "start_seq": d["start_seq"],
            "solubility": d["solubility"] - d["d_solubility"],
            "nonfouling": d["nonfouling"] - d["d_nonfouling"],
            "hemolysis": d["hemolysis"] - d["d_hemolysis"]}

for line in open(AGG):
    d = json.loads(line)
    key = (d["seq_id"], d["candidate"], d["edit_type"])
    if key in seen:
        continue
    seen.add(key)
    rows.append({"seq_id": d["seq_id"], "start_seq": d["start_seq"], "cand": d["candidate"],
                 "edit_type": d["edit_type"], "solubility": d["solubility"],
                 "nonfouling": d["nonfouling"], "hemolysis": d["hemolysis"],
                 "len_after": d["length_after"]})

starts = sorted({r["seq_id"] for r in rows})
by_type = collections.Counter(r["edit_type"] for r in rows)

# ---- sanity gate against the pinned numbers --------------------------------
n_total = len(rows)
n_feas_05 = sum(feas(r, 0.50) for r in rows)
print("=== sanity gate vs AUDIT 44 pins ===")
print(f"starts            {len(starts):>6}   expect     73")
print(f"candidates        {n_total:>6}   expect  19236")
print(f"feasible @0.50    {n_feas_05:>6}   expect   4737")
print(f"by type           {dict(by_type)}")
print(f"  expect          {{'substitution': 8683, 'insertion': 10143, 'deletion': 410}}")
ok = (len(starts) == 73 and n_total == 19236 and n_feas_05 == 4737
      and by_type["substitution"] == 8683 and by_type["insertion"] == 10143
      and by_type["deletion"] == 410)
print("GATE:", "PASS" if ok else "FAIL")
if not ok:
    print("\nAborting: cannot reproduce the pinned enumeration, so the sweep would "
          "not be the same space.")
    sys.exit(1)

# index per start
sub_by_start = collections.defaultdict(list)
all_by_start = collections.defaultdict(list)
for r in rows:
    all_by_start[r["seq_id"]].append(r)
    if r["edit_type"] == "substitution":
        sub_by_start[r["seq_id"]].append(r)

# ---- threshold sweep, paired per start -------------------------------------
print("\n=== paired per-start sweep (73 starts) ===")
print(f"{'t':>5} {'N_sub_empty':>12} {'N_rescued':>10} {'N_full_empty':>13} "
      f"{'N_both_empty':>13} {'pooled_sub':>11} {'pooled_full':>12}")
rescued_sets = {}
for t in GRID:
    n_sub_empty = n_rescued = n_full_empty = 0
    rescued = []
    for s in starts:
        sub_ok = any(feas(r, t) for r in sub_by_start[s])
        full_ok = any(feas(r, t) for r in all_by_start[s])
        if not sub_ok:
            n_sub_empty += 1
            if full_ok:
                n_rescued += 1
                rescued.append(s)
        if not full_ok:
            n_full_empty += 1
    rescued_sets[t] = rescued
    # N_both_empty == N_full_empty here: full space contains the sub space, so
    # full empty implies sub empty.
    ps = sum(feas(r, t) for r in rows if r["edit_type"] == "substitution")
    pf = sum(feas(r, t) for r in rows)
    nsub = by_type["substitution"]
    print(f"{t:>5.2f} {n_sub_empty:>12} {n_rescued:>10} {n_full_empty:>13} "
          f"{n_full_empty:>13} {ps/nsub:>11.4f} {pf/n_total:>12.4f}")

print("\n=== rescued start ids (substitution empty, sub+ins+del non-empty) ===")
for t in GRID:
    r = rescued_sets[t]
    print(f"t={t:.2f}  n={len(r):>2}  {', '.join(r) if r else '(none)'}")

# ---- binding property among starts with no feasible neighbour at all -------
print("\n=== binding property, starts with NO feasible neighbour in the full space ===")
print("(counts the start's OWN failing properties at that t; a start may fail several)")
print(f"{'t':>5} {'n_starts':>9} {'hem':>5} {'nf':>5} {'sol':>5}  {'hem_only':>9} {'nf_only':>8} {'sol_only':>9} {'multi':>6}")
for t in GRID:
    blocked = [s for s in starts if not any(feas(r, t) for r in all_by_start[s])]
    c = collections.Counter()
    solo = collections.Counter()
    multi = 0
    for s in blocked:
        sc = start_scores[s]
        fails = []
        if sc["hemolysis"] > t:
            fails.append("hem")
        if sc["nonfouling"] < t:
            fails.append("nf")
        if sc["solubility"] < t:
            fails.append("sol")
        for f in fails:
            c[f] += 1
        if len(fails) == 1:
            solo[fails[0]] += 1
        elif len(fails) > 1:
            multi += 1
    print(f"{t:>5.2f} {len(blocked):>9} {c['hem']:>5} {c['nf']:>5} {c['sol']:>5}  "
          f"{solo['hem']:>9} {solo['nf']:>8} {solo['sol']:>9} {multi:>6}")

# ---- length bias check -----------------------------------------------------
print("\n=== length bias: feasible rate @0.50 by resulting length x operation ===")
lens = sorted({r["len_after"] for r in rows})
print(f"{'len':>4} {'sub_n':>7} {'sub_rate':>9} {'ins_n':>7} {'ins_rate':>9} "
      f"{'del_n':>7} {'del_rate':>9} {'all_n':>7} {'all_rate':>9}")
for L in lens:
    cells = []
    for et in ("substitution", "insertion", "deletion"):
        g = [r for r in rows if r["len_after"] == L and r["edit_type"] == et]
        f = sum(feas(r, 0.50) for r in g)
        cells.append((len(g), f / len(g) if g else float("nan")))
    g = [r for r in rows if r["len_after"] == L]
    f = sum(feas(r, 0.50) for r in g)
    cells.append((len(g), f / len(g)))
    row = f"{L:>4}"
    for n, rate in cells:
        row += f" {n:>7} {rate:>9.4f}" if n else f" {n:>7} {'-':>9}"
    print(row)

# same, but holding the PARENT length fixed: within one parent length, does an
# insertion beat a substitution? This is the comparison that separates a
# length-driven predictor effect from an operation effect.
print("\n=== length bias controlled: parent length fixed, rate @0.50 by operation ===")
plen = {}
for s in starts:
    plen[s] = len(start_scores[s]["start_seq"])
print(f"{'parent_len':>10} {'n_starts':>9} {'sub_n':>7} {'sub_rate':>9} "
      f"{'ins_n':>7} {'ins_rate':>9} {'del_n':>7} {'del_rate':>9}")
for PL in sorted(set(plen.values())):
    ids = {s for s in starts if plen[s] == PL}
    row = f"{PL:>10} {len(ids):>9}"
    for et in ("substitution", "insertion", "deletion"):
        g = [r for r in rows if r["seq_id"] in ids and r["edit_type"] == et]
        f = sum(feas(r, 0.50) for r in g)
        row += f" {len(g):>7} {f/len(g):>9.4f}" if g else f" {0:>7} {'-':>9}"
    print(row)

# per-property mean by resulting length, to see which predictor moves with length
print("\n=== mean score by resulting length (which property tracks length) ===")
print(f"{'len':>4} {'n':>7} {'mean_sol':>9} {'mean_nf':>9} {'mean_hem':>9}")
for L in lens:
    g = [r for r in rows if r["len_after"] == L]
    print(f"{L:>4} {len(g):>7} {sum(r['solubility'] for r in g)/len(g):>9.4f} "
          f"{sum(r['nonfouling'] for r in g)/len(g):>9.4f} "
          f"{sum(r['hemolysis'] for r in g)/len(g):>9.4f}")
