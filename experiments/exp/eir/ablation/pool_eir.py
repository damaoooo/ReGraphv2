"""S11 EIR ablation pool: pool r2 minus mips64 rows minus rows without EIR text, then singleton groups dropped again.
keys.parquet row space unchanged; saved as pools/<ds>/pool_rows_eir.npy (cpu_seed42 untouched).
EIR availability per pool row: keys.rell_row_O0 (row of <ds> O0-fused test_final_set) must appear as o0_row in the
EIR delivery's test_final_set/o0_row_map.parquet. Steps appended to pools/<ds>/pool_report.json under 'r2_eir'.
usage: pool_eir.py <dataset1|coreutils> <EIR test_final_set dir with o0_row_map.parquet>
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ds, eir_test = sys.argv[1], Path(sys.argv[2])
P = Path('/artifact/rell/workspace/exp/pools') / ds
k = pd.read_parquet(P / 'keys.parquet')
assert (k.row.to_numpy() == np.arange(len(k))).all()
pool = np.load(f'/artifact/rell/workspace/exp/lists/cpu_seed42/{ds}/pool_rows.npy')
keep = np.zeros(len(k), bool); keep[pool] = True
steps = []
n0 = int(keep.sum())
keep &= (k.arch != 'mips64').to_numpy()
steps.append({'step': 'eir-1 not mips64 (rev.ng has no MIPS64)', 'before': n0, 'after': int(keep.sum()), 'removed': n0 - int(keep.sum())})
have = set(pd.read_parquet(eir_test / 'o0_row_map.parquet').o0_row.astype(int))
n1 = int(keep.sum())
keep &= k.rell_row_O0.map(lambda r: int(r) in have).to_numpy()
steps.append({'step': 'eir-2 EIR text exists (rev.ng lifted, address matched)', 'before': n1, 'after': int(keep.sum()), 'removed': n1 - int(keep.sum())})
gcols = ['project', 'library', 'function_name'] if ds == 'dataset1' else ['program', 'function_name']
kk = k[keep]
single = kk.row[kk.groupby(gcols).row.transform('size') < 2].to_numpy()
n2 = int(keep.sum()); keep[single] = False
steps.append({'step': 'eir-3 drop singleton groups again', 'before': n2, 'after': int(keep.sum()), 'removed': len(single)})
rows = np.flatnonzero(keep).astype(np.uint32)
np.save(P / 'pool_rows_eir.npy', rows)
rep = json.loads((P / 'pool_report.json').read_text())
rep['r2_eir'] = {'source': str(eir_test), 'steps': steps, 'pool_rows': int(len(rows)), 'groups': int(k.iloc[rows].groupby(gcols).ngroups)}
(P / 'pool_report.json').write_text(json.dumps(rep, indent=1))
for s in steps: print(ds, s)
print(ds, 'pool r2_eir', len(rows), 'groups', rep['r2_eir']['groups'])
