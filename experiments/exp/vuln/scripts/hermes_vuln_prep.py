"""S12 HermesSim inputs for one arm, as s6_hermes/build_summaries.py: cfg_summary files ({idb_path: [{start_ea,
func_name, nodes: [[bb_va_hex, bb_len]], edges}]}, functions sorted by address) from the arm's rell.ida
<bin>_acfg_features.json (block count checked against functions.json bb_num), the inference CSV
(idb_path, fva, func_name, pool_row = vuln row) and the binaries root for lift_cluster (IDBs -> root).
Function names are the original's for both arms, as in the pools.
usage: hermes_vuln_prep.py <original|Oc>
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
arm = sys.argv[1]
H = V / 'hermes'
k = pd.read_csv(V / 'feat' / arm / 'keys.csv', dtype=str, keep_default_na=False)
rows = pd.read_csv(V / 'pool/rows.csv', keep_default_na=False).set_index('row')
col = 'fva' if arm == 'original' else 're_fva'
hx = lambda x: hex(int(x, 16))  # noqa: E731
jobs = {json.load(open(c))['idb_path']: c.parent / 'outputs' for c in (V / 'talos' / f'out_{arm}').glob('*/attempt-*/result.json')}
summ = H / 'cfg_summary' / arm
summ.mkdir(parents=True, exist_ok=True)
csv_rows, report = [], []
for idb, g in k.groupby('idb_path'):
    out = jobs[idb]
    acfg = json.load(open(next(out.glob('*_acfg_features.json'))))[idb]
    bb = {hx(f['fva']): f['bb_num'] for f in json.load(open(out / 'functions.json'))}
    want = sorted(((hx(a), rows.loc[int(r), 'func_name'], int(r)) for r, a in zip(g.row, g[col])), key=lambda x: int(x[0], 16))
    finfos, miss, bad = [], 0, 0
    for fva, name, r in want:
        f = acfg.get(fva)
        if f is None:
            miss += 1
            continue
        nodes = [[hex(int(va)), b['bb_len']] for va, b in f['basic_blocks'].items()]
        bad += len(nodes) != bb.get(fva, -1)
        finfos.append({'start_ea': fva, 'func_name': name, 'nodes': nodes, 'edges': f['edges']})
        csv_rows.append({'idb_path': idb, 'fva': fva, 'func_name': name, 'pool_row': r})
    (summ / (os.path.basename(idb)[:-4] + '_cfg_summary.json')).write_text(json.dumps({idb: finfos}))
    report.append({'idb_path': idb, 'wanted': len(want), 'written': len(finfos), 'missing': miss, 'bb_mismatch': bad})
pd.DataFrame(csv_rows).to_csv(H / f'testing_vuln_{arm}.csv', index=False)
root = H / 'roots' / arm / 'Dataset-Vulnerability'
root.mkdir(parents=True, exist_ok=True)
for idb in jobs:
    name = os.path.basename(idb)[:-4]
    src = V / 'inputs/vuln' / name if arm == 'original' else V / 're_Oc_fix3/vuln' / (name + '.re')
    dst = root / (name if arm == 'original' else name + '.re')
    if not dst.exists():
        dst.symlink_to(src)
print(json.dumps(report, indent=1))
