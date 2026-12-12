"""Exploratory generator stratification; permutation keeps each start's seeds paired."""
import csv
import hashlib
import json
import random
import statistics
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/derived'
GEN=('hem','nf','sol')
SIZES=(49,16,8)
PERMUTATIONS=100000


def statistic(groups):
    all_values=[x for group in groups for x in group]
    overall=statistics.mean(all_values)
    return sum(len(g)*(statistics.mean(g)-overall)**2 for g in groups)


def main():
    inputs=('data/starts_v1_73.json','results/derived/margin_arms_v1.csv')
    blobs={p:subprocess.check_output(['git','show','HEAD:'+p],cwd=ROOT) for p in inputs}
    assert all((ROOT/p).read_bytes()==b for p,b in blobs.items())
    rows=list(csv.DictReader((OUT/'margin_arms_v1.csv').open(newline='',encoding='utf-8')))
    starts=json.loads((ROOT/'data/starts_v1_73.json').read_text())['starts']
    seqs={s['seq_id']:s['sequence'] for s in starts}
    assert len(seqs)==73
    assert tuple(sum(k.startswith(g+'_') for k in seqs) for g in GEN)==SIZES
    arms=('claude-sonnet-5-5','gpt-6-luna','random')
    counts=[]; tests=[]
    for arm in arms:
        byseed={}
        for row in rows:
            if row['arm'] != arm: continue
            seed=int(row['seed']); sid=row['seq_id']
            assert sid in seqs and seqs[sid]==row['start_seq']
            d=byseed.setdefault(seed,{})
            assert sid not in d
            assert row['final_feasible'] in ('True','False')
            d[sid]=int(row['final_feasible']=='True')
        assert len(byseed)==(10 if arm=='random' else 3) and all(len(x)==73 for x in byseed.values())
        for seed,d in sorted(byseed.items()):
            for g,n in zip(GEN,SIZES):
                recovered=sum(d[sid] for sid in seqs if sid.startswith(g+'_'))
                counts.append({'arm':arm,'seed':seed,'generator':g,'n_starts':n,'feasible':recovered,'fraction':recovered/n})
        groups=[[statistics.mean(d[sid] for d in byseed.values()) for sid in seqs if sid.startswith(g+'_')] for g in GEN]
        observed=statistic(groups); values=[v for group in groups for v in group]
        r=random.Random(20261129); exceed=0
        for _ in range(PERMUTATIONS):
            r.shuffle(values)
            s=statistic((values[:49],values[49:65],values[65:]))
            exceed+=s>=observed-1e-14
        tests.append({'arm':arm,'test':'start-level label permutation on seed-averaged binary feasibility',
                      'statistic':'weighted between-generator sum of squares','observed':observed,
                      'permutations':PERMUTATIONS,'permutation_seed':20261129,'exceedances':exceed,
                      'p_value_plus_one':(exceed+1)/(PERMUTATIONS+1),
                      'mean_recovered_fraction_by_generator':{g:statistics.mean(v) for g,v in zip(GEN,groups)},
                      'warning':'Exploratory; minimum generator has only 8 independent starts and power is low. Repeated seeds are not independent starts. Generator is observational, not randomized; this is not a causal test. No multiple-testing adjustment across arms.'})
    with (OUT/'generator_heterogeneity_v1_counts.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(counts[0])); w.writeheader(); w.writerows(counts)
    result={'scope':'three originally compared arms; all seed-level recovery counts',
            'input_blobs_sha256':{p:hashlib.sha256(b).hexdigest() for p,b in blobs.items()},
            'generator_sizes':dict(zip(GEN,SIZES)),'tests':tests,
            'interpretation':'Only the 73 originally infeasible starts are included. Smallest generator n=8; low power and p-values must be reported together. Generator is not randomized; no inference of causation. Zero LLM or predictor calls.'}
    (OUT/'generator_heterogeneity_v1_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    for test in tests:
        print(f"{test['arm']}: p={test['p_value_plus_one']:.6f}; smallest generator n=8, low power; means={test['mean_recovered_fraction_by_generator']}")


if __name__=='__main__': main()
