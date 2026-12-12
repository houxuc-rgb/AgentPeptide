"""Analyse the preregistered sweep from its archived predictions; no predictor or LLM."""
import csv
import gzip
import hashlib
import json
import random
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/derived'
AA = 'ACDEFGHIKLMNPQRSTVWY'


def ok(s):
    return s['solubility'] >= .5 and s['nonfouling'] >= .5 and s['hemolysis'] <= .5


def margin(s):
    return min(s['solubility']-.5, s['nonfouling']-.5, .5-s['hemolysis'])


def rng(seed, sid, aa):
    p = f'trivial_polar_v1|{seed}|{sid}|{aa}'.encode()
    return random.Random(int.from_bytes(hashlib.blake2b(p, digest_size=8).digest(), 'little'))


def check_row(row, aa, order, seed):
    seq = row['start_seq']; scores = row['start_scores']; rejects = 0
    positions = [i for i, a in enumerate(seq) if a != aa]
    if order == 'uniform_random': rng(seed, row['seq_id'], aa).shuffle(positions)
    assert row['positions'] == positions and not ok(scores)
    assert len(row['history']) == row['n_candidates'] <= 5
    for i, h in enumerate(row['history']):
        assert not ok(scores) and rejects < 3
        child = seq[:positions[i]] + aa + seq[positions[i]+1:]
        assert h['parent'] == seq and h['candidate'] == child and child != seq
        deficits = {'solubility': .5-scores['solubility'], 'nonfouling': .5-scores['nonfouling'],
                    'hemolysis': scores['hemolysis']-.5}
        failed = {p for p in deficits if deficits[p] > 0}
        # Match the loop's stable tie order.
        target = max((p for p in ('solubility','nonfouling','hemolysis') if p in failed), key=deficits.get)
        assert h['target'] == target
        candidate = h['scores']
        new_failed = {p for p in deficits if (candidate[p] > .5 if p == 'hemolysis' else candidate[p] < .5)}
        improved = candidate[target] < scores[target] if target == 'hemolysis' else candidate[target] > scores[target]
        accepted = not (new_failed-failed) and improved
        assert h['accepted'] == accepted
        if accepted: seq, scores, rejects = child, candidate, 0
        else: rejects += 1
    reason = ('feasible' if ok(scores) else 'rounds_exhausted' if len(row['history']) >= 5 else
              'no_acceptable_progress' if rejects >= 3 else 'positions_exhausted')
    assert row['stop_reason'] == reason and row['final_seq'] == seq and row['final_scores'] == scores
    assert row['final_feasible'] == ok(scores) and row['final_margin'] == margin(scores)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    raw = json.loads(gzip.decompress((OUT/'trivial_polar_v1_raw.json.gz').read_bytes()))
    prereg = json.loads((OUT/'trivial_polar_v1_preregistration.json').read_text())
    starts = json.loads((ROOT/'data/starts_v1_73.json').read_text())['starts']
    assert len(raw['records']) == 221 and len(starts) == 73
    for path, expected in prereg['inputs_sha256'].items():
        blob = subprocess.check_output(['git', 'show', 'HEAD:' + path], cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest() == expected
        assert (ROOT/path).read_bytes().replace(b'\r\n', b'\n') == blob.replace(b'\r\n', b'\n')
    controllers = list(csv.DictReader((OUT/'margin_arms_v1.csv').open(newline='', encoding='utf-8')))
    arms = {}
    for c in controllers:
        if c['arm'] == 'random':
            continue
        arms.setdefault((c['arm'], int(c['seed'])), {})[c['seq_id']] = c
    assert len(arms) == 6 and all(len(x) == 73 for x in arms.values())
    homo = raw['records'][0]['results']['rows']
    assert len(homo) == 140 and len({(x['residue'], x['length']) for x in homo}) == 140
    homomap = {(x['residue'], x['length']): x for x in homo}
    homo_csv = []
    for x in homo:
        s=x['scores']; assert x['sequence'] == x['residue']*x['length']
        assert x['feasible'] == ok(s) and x['margin'] == margin(s)
        homo_csv.append({'residue':x['residue'], 'length':x['length'], 'sequence':x['sequence'],
                         'solubility':s['solubility'], 'nonfouling':s['nonfouling'], 'hemolysis':s['hemolysis'],
                         'sol_pass':s['solubility'] >= .5, 'nf_pass':s['nonfouling'] >= .5,
                         'hem_pass':s['hemolysis'] <= .5, 'feasible':x['feasible'], 'margin':x['margin']})
    write_csv(OUT/'trivial_polar_v1_homopolymers.csv', homo_csv)
    policies = {}
    for aa in AA:
        rows=[]
        for s in starts:
            x=homomap[(aa,len(s['sequence']))]
            rows.append({'seq_id':s['seq_id'], 'start_seq':s['sequence'], 'final_seq':x['sequence'],
                         'final_feasible':x['feasible'], 'final_margin':x['margin'], 'n_candidates':1})
        policies[('homopolymer', aa, 0)] = rows
    costs=[]
    for rec in raw['records'][1:]:
        cfg=rec['config']; aa=cfg['residue']; order=cfg['position_order']
        seed=cfg['random_seed'] if order == 'uniform_random' else 0
        rows=rec['results']['rows']; assert len(rows)==73 and rec['llm_calls']==0
        assert [(x['seq_id'],x['start_seq']) for x in rows] == [(x['seq_id'],x['sequence']) for x in starts]
        for row in rows: check_row(row,aa,order,seed)
        policies[(order,aa,seed)]=rows
        costs.append({'order':order,'residue':aa,'seed':seed,'recovered':sum(x['final_feasible'] for x in rows),
                      'mean_margin':statistics.mean(x['final_margin'] for x in rows),
                      'candidate_evaluations':sum(x['n_candidates'] for x in rows),
                      'predictor_forwards':rec['predictor_calls'], 'cache_hits':rec['cache_hits'],
                      'initial_predictor_forwards':cfg['initial_predictor_forwards'],
                      'candidate_predictor_forwards':cfg['candidate_predictor_forwards'],
                      'max_start_score_abs_delta':cfg['max_start_score_abs_delta_vs_committed'], 'llm_calls':0})
    assert len(policies)==240 and len(costs)==220
    write_csv(OUT/'trivial_polar_v1_run_costs.csv',costs)
    comparisons=[]; per_start=[]; summaries=[]
    for order in ('homopolymer','left_to_right','uniform_random'):
        for aa in AA:
            seeds=range(10) if order=='uniform_random' else range(1)
            recovered=[]; margins=[]
            for seed in seeds:
                rows=policies[(order,aa,seed)]
                recovered.append(sum(x['final_feasible'] for x in rows))
                margins.append(statistics.mean(x['final_margin'] for x in rows))
                for row in rows:
                    per_start.append({'order':order,'residue':aa,'seed':seed,'seq_id':row['seq_id'],
                                      'start_seq':row['start_seq'],'final_seq':row['final_seq'],
                                      'feasible':row['final_feasible'],'margin':row['final_margin'],
                                      'candidate_evaluations':row['n_candidates']})
                for (arm,arm_seed), lookup in sorted(arms.items()):
                    cs=[lookup[x['seq_id']] for x in rows]
                    assert all(c['start_seq']==x['start_seq'] for x,c in zip(rows,cs))
                    cf=[c['final_feasible']=='True' for c in cs]
                    comparisons.append({'order':order,'residue':aa,'policy_seed':seed,'arm':arm,'arm_seed':arm_seed,
                                        'policy_recovered':sum(x['final_feasible'] for x in rows),
                                        'arm_recovered':sum(cf),
                                        'policy_only':sum(x['final_feasible'] and not y for x,y in zip(rows,cf)),
                                        'arm_only':sum(not x['final_feasible'] and y for x,y in zip(rows,cf)),
                                        'policy_mean_margin':statistics.mean(x['final_margin'] for x in rows),
                                        'arm_mean_margin':statistics.mean(float(c['m']) for c in cs),
                                        'mean_paired_margin_difference':statistics.mean(x['final_margin']-float(c['m']) for x,c in zip(rows,cs))})
            summaries.append({'order':order,'residue':aa,'n_seeds':len(recovered),
                              'mean_recovered':statistics.mean(recovered),
                              'mean_feasible_fraction':statistics.mean(recovered)/73,
                              'mean_margin':statistics.mean(margins),
                              'meets_49_9_random_benchmark':statistics.mean(recovered)>=49.9})
    write_csv(OUT/'trivial_polar_v1_per_start.csv',per_start)
    write_csv(OUT/'trivial_polar_v1_comparisons.csv',comparisons)
    write_csv(OUT/'trivial_polar_v1_summary.csv',summaries)
    result={'preregistration_sha256':raw['preregistration_sha256'], 'readout':2 if any(x['meets_49_9_random_benchmark'] for x in summaries) else 1,
            'benchmark':49.9, 'summaries':summaries, 'n_homopolymers_feasible':sum(x['feasible'] for x in homo),
            'total_predictor_forwards':sum(x['predictor_calls'] for x in raw['records']),
            'total_cache_hits':sum(x['cache_hits'] for x in raw['records']), 'llm_calls':0,
            'max_initial_score_abs_difference':max(x['max_start_score_abs_delta'] for x in costs),
            'scope':'20 residues, both fixed orders; 10-seed average for uniform random; 73 starts equally weighted; no identity',
            'caution':'Homopolymers are de novo constructions; fixed policies are loop-constrained and budget-limited. All measurements use the same predictor and are not experimental validation.'}
    (OUT/'trivial_polar_v1_results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(f"readout={result['readout']}; homopolymers feasible={result['n_homopolymers_feasible']}/140; "
          f"forwards={result['total_predictor_forwards']}; cache_hits={result['total_cache_hits']}; llm=0")
    for order in ('homopolymer','left_to_right','uniform_random'):
        rows=[x for x in summaries if x['order']==order]
        print(order + ': ' + ', '.join(f"{x['residue']}={x['mean_recovered']:.1f}({x['mean_margin']:.4f})" for x in rows))


if __name__ == '__main__': main()
