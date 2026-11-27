"""v1.11: pool r2b = pool r2 minus the rows whose Hex-Rays pseudocode (DEJINA input) failed on either side, then
singleton groups dropped again. The keys.parquet row space is unchanged; the new pool is a subset of rows, saved as
pools/<ds>/pool_rows_dejina.npy (pool_rows.npy of cpu_seed42 stays as it is). Each failed record is checked against
keys (row, fva / re_fva, key = sha256(idb_path)[:20]). Appends the steps to pools/<ds>/pool_report.json under 'r2b'.
usage: pool_dejina.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
X = Path('/artifact/rell/workspace/data/dejina-pseudo')
for ds in ('dataset1', 'coreutils'):
    P = EXP / 'pools' / ds
    k = pd.read_parquet(P / 'keys.parquet')
    assert (k.row.to_numpy() == np.arange(len(k))).all()
    jkey = k.idb_path.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:20]).to_numpy()
    seen = {}
    failed = {}
    for v, col in (('original', 'fva'), ('Oc', 're_fva')):
        fv = k[col].str.lower().to_numpy()
        n = 0
        bad = set()
        for f in sorted((X / v).glob(f'{ds}_*.jsonl')):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                i = r['i']
                assert r['dataset'] == ds and r['variant'] == v and 0 <= i < len(k), r
                assert r['key'] == jkey[i] and r['fva'].lower() == fv[i], (ds, v, i, r['key'], jkey[i], r['fva'], fv[i])
                n += 1
                if 'code' not in r:
                    bad.add(i)
        assert n == len(k), (ds, v, n, len(k))  # every pool row exactly once
        failed[v] = bad
    drop = failed['original'] | failed['Oc']
    rep = json.loads((P / 'pool_report.json').read_text())
    gcols = ['project', 'library', 'function_name'] if ds == 'dataset1' else ['program', 'function_name']
    keep = np.ones(len(k), bool)
    keep[sorted(drop)] = False
    steps = [{'step': 'r2b-1 Hex-Rays pseudocode (DEJINA) decompiled on both sides', 'before': int(len(k)),
              'after': int(keep.sum()), 'removed': int(len(drop)),
              'note': f"failed original {len(failed['original'])}, Oc {len(failed['Oc'])}, both {len(failed['original'] & failed['Oc'])}"}]
    kk = k[keep]
    size = kk.groupby(gcols).row.transform('size')
    single = kk.row[size < 2].to_numpy()
    keep[single] = False
    steps.append({'step': 'r2b-2 drop singleton groups again', 'before': int(len(kk)), 'after': int(keep.sum()),
                  'removed': int(len(single)), 'note': ''})
    rows = np.flatnonzero(keep).astype(np.uint32)
    np.save(P / 'pool_rows_dejina.npy', rows)
    rep['r2b'] = {'source': 'dejina-pseudo failed records (any side)', 'steps': steps, 'pool_rows': int(len(rows)),
                  'groups': int(k.iloc[rows].groupby(gcols).ngroups), 'dropped_rows_failed': sorted(int(x) for x in drop),
                  'dropped_rows_singleton': sorted(int(x) for x in single)}
    (P / 'pool_report.json').write_text(json.dumps(rep, indent=1))
    for s in steps:
        print(ds, s, flush=True)
    print(ds, 'pool r2b', len(rows), 'groups', rep['r2b']['groups'], flush=True)
