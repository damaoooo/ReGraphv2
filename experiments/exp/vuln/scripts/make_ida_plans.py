"""S12: plans + idbs archives for the CLAP / DEJINA exporters (clap_export.py, dejina_export.py), one per arm.

The databases are the rell.ida .i64 of talos/out_<arm> (fresh analysis, Lumina off: the same kind as the S2 idbs). Key =
the rell.ida job directory (sha256(idb_path)[:20], identical for a binary and its .re), so the Oc phase finds the
original's keep list. Plan: {"vuln": {key: {"idb_path", "dataset": "vuln", "funcs": [[row, ea], ...]}}}; archive
ida/<arm>/idbs/vuln.tar.zst with <key>.i64.
usage: make_ida_plans.py <original|Oc>
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
arm = sys.argv[1]
k = pd.read_csv(V / 'feat' / arm / 'keys.csv', dtype=str, keep_default_na=False)
col = 'fva' if arm == 'original' else 're_fva'
jobs = {}
for c in (V / 'talos' / f'out_{arm}').glob('*/attempt-*/result.json'):
    jobs[json.load(open(c))['idb_path']] = (c.parent.parent.name, next(c.parent.glob('*.i64')))
plan = {}
for idb, g in k.groupby('idb_path'):
    key, _ = jobs[idb]
    plan[key] = {'idb_path': idb, 'dataset': 'vuln',
                 'funcs': [[int(r), int(a, 16)] for r, a in sorted(zip(g.row, g[col]), key=lambda x: int(x[0]))]}
out = V / 'ida' / arm
(out / 'idbs').mkdir(parents=True, exist_ok=True)
(out / 'plan.json').write_text(json.dumps({'vuln': plan}))
with tempfile.TemporaryDirectory(dir=V / 'ida') as tmp:
    for idb, (key, db) in jobs.items():
        (Path(tmp) / f'{key}.i64').symlink_to(db)
    subprocess.run(['tar', '-I', 'zstd', '-chf', str(out / 'idbs/vuln.tar.zst'), '-C', tmp] +
                   [f'{key}.i64' for key, _ in jobs.values()], check=True)
print(arm, {p['idb_path'].split('_', 1)[1]: len(p['funcs']) for p in plan.values()})
