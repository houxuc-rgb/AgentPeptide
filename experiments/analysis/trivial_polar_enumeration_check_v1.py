"""Compare all scored initial-neighbour trials against committed enumerations."""
import csv
import gzip
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/derived'


def ok(s):
    return s[0]>=.5 and s[1]>=.5 and s[2]<=.5


def accept(parent,candidate,target):
    if ok(candidate): return True
    def failed(v):
        return {i for i,x in enumerate(v) if (x>.5 if i==2 else x<.5)}
    idx={'solubility':0,'nonfouling':1,'hemolysis':2}[target]
    return not (failed(candidate)-failed(parent)) and (candidate[idx]<parent[idx] if idx==2 else candidate[idx]>parent[idx])


def main():
    with (OUT/'margin_v1_enumerations.csv').open(newline='',encoding='utf-8') as f:
        enum={(r['seq_id'],r['candidate']):r for r in csv.DictReader(f) if r['space']=='sub'}
    assert len(enum)==8683
    raw=json.loads(gzip.decompress((OUT/'trivial_polar_v1_raw.json.gz').read_bytes()))
    n=0; maxdelta=0.; differences=[]
    for rec in raw['records'][1:]:
        for row in rec['results']['rows']:
            for h in row['history']:
                if h['parent']!=row['start_seq']: continue
                e=enum[(row['seq_id'],h['candidate'])]; s=h['scores']
                x=tuple(s[k] for k in ('solubility','nonfouling','hemolysis'))
                y=tuple(float(e[k]) for k in ('sol','nf','hem'))
                p=tuple(row['start_scores'][k] for k in ('solubility','nonfouling','hemolysis'))
                maxdelta=max(maxdelta,*(abs(a-b) for a,b in zip(x,y))); n+=1
                if ok(x)!=ok(y) or accept(p,y,h['target'])!=h['accepted']:
                    differences.append((rec['name'],row['seq_id'],h['candidate']))
    assert n and maxdelta<1e-5 and not differences
    data={'initial_neighbour_evaluations_checked':n,'max_abs_score_difference':maxdelta,
          'feasibility_or_acceptance_disagreements':len(differences),
          'scope':'initial-neighbour trials; moved-parent trials have no committed enumeration',
          'llm_calls':0,'predictor_calls':0}
    (OUT/'trivial_polar_v1_enumeration_check.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(data,sort_keys=True))


if __name__=='__main__': main()
