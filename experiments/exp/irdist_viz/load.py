"""Per-pair normalized-IR edit distances (normkd_edit = the report's IR-distance table) by level and pair kind.
XA, XC: v2 pairs (stats-irsim-v2); XO, XM, NEG: v1 pairs (stats/irsim) - as summary_norm.md / table_norm.json.
Writes irdist_<ds>.npz with arrays '<level>_<kind>' (float32, nulls dropped) and checks every mean against table_norm.json.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

D = Path('/artifact/rell/workspace/data')
OUT = Path(__file__).resolve().parent
LEVELS = ['O0', 'O1', 'O2', 'O3', 'Os', 'Oz', 'Oc']
RUNS = {'coreutils': ('cu_v1', 'cu_v2'), 'Dataset-1': ('d1_v1', 'd1_v2')}
for ds, (v1, v2) in RUNS.items():
    kind1 = pq.read_table(D / f'stats/irsim/{ds}/pairs.parquet', columns=['pair', 'kind']).to_pandas().set_index('pair').kind
    kind2 = pq.read_table(D / f'stats-irsim-v2/{ds}/pairs.parquet', columns=['pair', 'kind']).to_pandas().set_index('pair').kind
    table = json.load(open(D / f'stats-irsim-norm/{ds}/table_norm.json'))['table']['normkd_edit']
    arrs, worst = {}, 0.0
    for L in LEVELS:
        for run, kmap, kinds in ((v1, kind1, {'XO': 'XO', 'XM': 'XM', 'NEG': 'NEG_v1'}), (v2, kind2, {'XA': 'XA', 'XC': 'XC'})):
            t = pq.read_table(D / f'stats-irsim-norm/dist/{run}/dist_norm_{L}.parquet', columns=['pair', 'normkd_edit']).to_pandas()
            t['kind'] = kmap.reindex(t.pair.to_numpy()).to_numpy()
            for k, tk in kinds.items():
                x = t.loc[t.kind == k, 'normkd_edit'].dropna().to_numpy(np.float32)
                arrs[f'{L}_{k}'] = x
                ref = table[L][tk]
                assert len(x) == ref['n'], (ds, L, k, len(x), ref['n'])
                worst = max(worst, abs(float(x.mean(dtype=np.float64)) - ref['mean']))
    np.savez_compressed(OUT / f'irdist_{ds}.npz', **arrs)
    print(ds, 'arrays', len(arrs), 'max |mean - table| =', f'{worst:.2e}')
