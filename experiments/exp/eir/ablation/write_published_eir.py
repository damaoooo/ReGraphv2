"""Write lists/cpu_seed42_eir/PUBLISHED.json (same schema as cpu_seed42) after the coreutils tests PASS."""
import hashlib, json
from pathlib import Path

E = Path('/artifact/rell/workspace/exp'); R = E / 'lists/cpu_seed42_eir'


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


s = json.loads((R / 'coreutils/summary.json').read_text())
assert 'coreutils PASS' in (E / 'eir/ablation/test.log').read_text()
pub = {'protocol': 'cpu_seed42_eir',
       'note': 'S11 ablation-only lists (coreutils): r2 coreutils pool minus mips64 and minus rows without every EIR-ablation '
               'input (pools/coreutils/pool_report.json r2_eir); main results stay on cpu_seed42',
       'plan': '~/Downloads/rell/workspace/docs/EXPERIMENT_PLAN.md S11', 'sampler': 'eir/ablation/sample_eir.py (s3/sample.py unchanged)',
       'subsets': {'coreutils': {'keys': 'pools/coreutils/keys.parquet', 'keys_sha256': sha(E / 'pools/coreutils/keys.parquet'),
                                 'pool_rows': s['pool_rows'], 'queries': {t: v['queries'] for t, v in s['tasks'].items()},
                                 'manifest_sha256': sha(R / 'coreutils/MANIFEST.json'), 'tests': 'PASS',
                                 'tests_log': 'eir/ablation/test.log'}}}
(R / 'PUBLISHED.json').write_text(json.dumps(pub, indent=1))
print(json.dumps(pub['subsets']['coreutils']['queries']))
