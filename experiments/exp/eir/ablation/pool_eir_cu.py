"""S11 ablation pool for coreutils (A and B share it): the r2 coreutils pool, minus
  1 mips64 rows (rev.ng has no MIPS64),
  2 rows without complete EIR .re Talos inputs (disasm / FSS / Catalog1-128 valid; baselines/pool/coreutils/EIR/eir_rows.parquet),
  3 rows without EIR .re CLAP assembly (eir-re/clap-export),
  4 rows whose EIR .re Hex-Rays pseudocode is None (eir-re/dejina-pseudo),
  5 rows whose original or Oc .re pseudocode failed (dejina-pseudo; DEJINA is one of the ablation methods),
  6 rows without EIR text (keys.rell_row_O0 not in eir/coreutils-EIR-rell/o0_row_map.parquet),
then singleton (program, function_name) groups dropped again. keys.parquet row space unchanged.
Writes pools/coreutils/pool_rows_eir.npy and pool_report.json['r2_eir'].
"""
import glob, json
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path('/artifact/rell/workspace/exp'); P = EXP / 'pools/coreutils'
k = pd.read_parquet(P / 'keys.parquet')
assert (k.row.to_numpy() == np.arange(len(k))).all()
keep = np.zeros(len(k), bool); keep[np.load(EXP / 'lists/cpu_seed42/coreutils/pool_rows.npy')] = True
steps = []


def step(name, mask):
    global keep
    b = int(keep.sum()); keep &= mask; steps.append({'step': name, 'before': b, 'after': int(keep.sum()), 'removed': b - int(keep.sum())})


def rows_with(pattern, field):
    ok = set()
    for f in glob.glob(pattern):
        for line in open(f):
            r = json.loads(line)
            if r.get(field):
                ok.add(int(r['i']))
    return ok


step('1 not mips64', (k.arch != 'mips64').to_numpy())
er = pd.read_parquet(EXP / 'baselines/pool/coreutils/EIR/eir_rows.parquet')
ok2 = set(er.row[er.status == 'ok'].astype(int))
step('2 EIR .re Talos inputs (disasm, FSS, Catalog1) present', k.row.isin(ok2).to_numpy())
ok3 = rows_with('/artifact/rell/workspace/data/eir-re/clap-export/EIR/*.jsonl', 'asm')
step('3 EIR .re CLAP assembly present', k.row.isin(ok3).to_numpy())
ok4 = rows_with('/artifact/rell/workspace/data/eir-re/dejina-pseudo/EIR/*.jsonl', 'code')
step('4 EIR .re Hex-Rays pseudocode not None', k.row.isin(ok4).to_numpy())
r2b = json.loads((P / 'pool_report.json').read_text())['r2b']
bad5 = set(r2b['dropped_rows_failed'])
step('5 original and Oc .re pseudocode present (DEJINA r2b failures)', ~k.row.isin(bad5).to_numpy())
have6 = set(pd.read_parquet('/artifact/rell/workspace/data/eir/coreutils-EIR-rell/o0_row_map.parquet').o0_row.astype(int))
step('6 EIR text present (rell, via rell_row_O0)', k.rell_row_O0.map(lambda r: int(r) in have6).to_numpy())
kk = k[keep]
single = kk.row[kk.groupby(['program', 'function_name']).row.transform('size') < 2].to_numpy()
b = int(keep.sum()); keep[single] = False
steps.append({'step': '7 drop singleton groups again', 'before': b, 'after': int(keep.sum()), 'removed': len(single)})
rows = np.flatnonzero(keep).astype(np.uint32)
np.save(P / 'pool_rows_eir.npy', rows)
rep = json.loads((P / 'pool_report.json').read_text())
rep['r2_eir'] = {'note': 'S11 ablation-only pool (cpu_seed42_eir); main results stay on cpu_seed42', 'steps': steps,
                 'pool_rows': int(len(rows)), 'groups': int(k.iloc[rows].groupby(['program', 'function_name']).ngroups)}
(P / 'pool_report.json').write_text(json.dumps(rep, indent=1))
for s in steps: print(s)
print('pool r2_eir', len(rows), 'groups', rep['r2_eir']['groups'])
