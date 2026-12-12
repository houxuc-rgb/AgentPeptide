"""Recompute paper table summaries from released records; no model or API calls."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / 'results' / 'derived'


def rows(name):
    with (DERIVED / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def flag(value):
    return str(value).lower() == 'true'


pool = rows('e1b_pool300_per_start.csv')
assert len(pool) == 300 and sum(not flag(r['start_feasible']) for r in pool) == 73
print('Pool:', len(pool), 'starts;', sum(not flag(r['start_feasible']) for r in pool), 'initially infeasible')

arms = {'Claude': 'fb_claude_v1_73_s', 'Luna': 'fb_v1_73_s', 'Random': 'rc_v1_73_s'}
print('\nTable 2: arm, runs, mean candidates, controller calls, predictor calls')
run_root = ROOT / 'experiments' / 'feedback_refine' / 'runs'
for arm, prefix in arms.items():
    group = []
    for seed in range(10 if arm == 'Random' else 3):
        man = json.loads((run_root / (prefix + str(seed)) / 'manifest.json').read_text(encoding='utf-8'))
        starts = man['extra']['summary']['rows']
        assert len(starts) == 73
        candidates = sum(r['n_candidates'] for r in starts)
        assert man['predictor_calls'] == 3 * (73 + candidates) - man['cache_hits']
        group.append((candidates, man['llm_calls'], man['predictor_calls']))
    print(arm, len(group), *(round(statistics.mean(x), 3) for x in zip(*group)))
costs = rows('trivial_polar_v1_run_costs.csv')
for ordering in ('left_to_right', 'uniform_random'):
    group = [r for r in costs if r['residue'] == 'P' and r['order'] == ordering]
    assert len(group) == (1 if ordering == 'left_to_right' else 10)
    print('Proline', ordering, len(group), *(round(statistics.mean(float(r[k]) for r in group), 3) for k in ('candidate_evaluations', 'llm_calls', 'predictor_forwards')))

print('\nSI Tables S5-S7: result length, property means and parent length')
for r in rows('length_tables_a2.csv'):
    print(','.join(r.values()))

print('\nSI Table S8: recovery by generator; permutation results')
data = json.loads((DERIVED / 'generator_heterogeneity_v1_results.json').read_text(encoding='utf-8'))
for r in data['tests']:
    print(r['arm'], r['mean_recovered_fraction_by_generator'], 'p=', r['p_value_plus_one'])

print('\nSI Table S9: residue; left recovery, feasible margin; random mean recovery, feasible margin')
policies = rows('trivial_polar_v1_per_start.csv')
for aa in 'ACDEFGHIKLMNPQRSTVWY':
    out = []
    for ordering in ('left_to_right', 'uniform_random'):
        selected = [r for r in policies if r['residue'] == aa and r['order'] == ordering]
        groups = defaultdict(list)
        for r in selected: groups[r['seed']].append(r)
        assert len(groups) == (1 if ordering == 'left_to_right' else 10)
        recovered = [sum(flag(r['feasible']) for r in g) for g in groups.values()]
        means = [statistics.mean(float(r['margin']) for r in g if flag(r['feasible'])) for g in groups.values()]
        out.extend((round(statistics.mean(recovered), 4), round(statistics.mean(means), 4)))
    print(aa, *out)

print('\nSI Table S10: residue, feasible count, lengths')
homopolymers = rows('trivial_polar_v1_homopolymers.csv')
assert len(homopolymers) == 140
for aa in 'ACDEFGHIKLMNPQRSTVWY':
    lengths = sorted(int(r['length']) for r in homopolymers if r['residue'] == aa and flag(r['feasible']))
    print(aa, len(lengths), ','.join(map(str, lengths)) or '--')
