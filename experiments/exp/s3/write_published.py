"""S3: write lists/cpu_seed42/PUBLISHED.json after both datasets' tests passed (refuses otherwise)."""
import hashlib
import json
import time
from pathlib import Path

EXP = Path('/artifact/rell/workspace/exp')
R = EXP / 'lists/cpu_seed42'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


assert not (R / 'PUBLISHED.json').exists()
out = {'protocol': 'cpu_seed42', 'published_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
       'plan': '~/Downloads/rell/workspace/docs/EXPERIMENT_PLAN.md v1.4 (§2 tasks, §3.1 sampling, §3.3 pools, appendix A)',
       'sampler': 's3/sample.py (reuses shared_candidates/sample_candidates.py unchanged)',
       'sampler_sha256': sha(EXP / 's3/sample.py'), 'readme': 'lists/README.md', 'subsets': {}}
for s in ['dataset1', 'coreutils']:
    t = json.loads((R / 'tests' / f'{s}.json').read_text())
    assert t['result'] == 'PASS', s
    summ = json.loads((R / s / 'summary.json').read_text())
    out['subsets'][s] = {'keys': f'pools/{s}/keys.parquet', 'keys_sha256': sha(EXP / 'pools' / s / 'keys.parquet'),
                         'pool_rows': summ['pool_rows'], 'queries': {k: v['queries'] for k, v in summ['tasks'].items()},
                         'manifest_sha256': sha(R / s / 'MANIFEST.json'), 'tests': 'PASS', 'test_report': f'tests/{s}.json'}
(R / 'PUBLISHED.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
