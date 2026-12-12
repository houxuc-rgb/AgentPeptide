"""Archive raw results and provenance of the preregistered residue sweep; no scoring."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'experiments/feedback_refine/runs'
OUT = ROOT / 'results/derived/trivial_polar_v1_raw.json.gz'
AA = 'ACDEFGHIKLMNPQRSTVWY'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    names = ['trivial_homopolymers_v1']
    names += [f'trivial_fixed_left_to_right_{aa}_s0' for aa in AA]
    names += [f'trivial_fixed_uniform_random_{aa}_s{seed}' for aa in AA for seed in range(10)]
    prereg_hash = sha((ROOT / 'results/derived/trivial_polar_v1_preregistration.json').read_bytes())
    script_hash = sha((ROOT / 'experiments/scripts/trivial_polar_scan_v1.py').read_bytes())
    records = []
    for name in names:
        folder = RUNS / name
        result_bytes = (folder / 'results.json').read_bytes()
        manifest_bytes = (folder / 'manifest.json').read_bytes()
        result, manifest = json.loads(result_bytes), json.loads(manifest_bytes)
        assert result['exp_id'] == manifest['exp_id'] == name
        assert manifest['llm_calls'] == 0
        assert manifest['config']['preregistration_sha256'] == prereg_hash
        assert manifest['config']['method_source_sha256'] == script_hash
        assert manifest['extra']['summary'] == result
        records.append({'name': name, 'results_sha256': sha(result_bytes),
                        'manifest_sha256': sha(manifest_bytes), 'results': result,
                        'config': manifest['config'], 'checkpoint_sha256': manifest['extra']['checkpoint_sha256'],
                        'predictor_calls': manifest['predictor_calls'], 'cache_hits': manifest['cache_hits'],
                        'llm_calls': manifest['llm_calls']})
    payload = json.dumps({'preregistration_sha256': prereg_hash, 'method_source_sha256': script_hash,
                          'records': records}, sort_keys=True, separators=(',', ':')).encode()
    OUT.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f'Archived {len(records)} runs; sha256={sha(OUT.read_bytes())}; zero LLM calls')


if __name__ == '__main__':
    main()
