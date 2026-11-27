"""S11 B: select the ablation rows (pool_rows_r2_eir, pool-row order) of the EIR body-first fused set into an HF dataset
for ReLL inference (trained O0 / Oc models, no training). Mapping: keys.rell_row_O0 (row of Coreutils-O0-fused
test_final_set) -> o0_row_map -> row of Coreutils-EIR-bodyfirst-fused test_final_set. Checks function_name and binary.
Also writes a 256-row check subset of Coreutils-Oc-fused (same pool rows) to verify that the local Oc model reproduces
the existing coreutils Oc embeddings.
usage: rell_eir_subset.py <eir_fused_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

src, out = Path(sys.argv[1]), Path(sys.argv[2])
E = Path('/artifact/rell/workspace/exp')
keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
k = keys.iloc[abl]
omap = pd.read_parquet(src / 'o0_row_map.parquet')
cols = [c for c in omap.columns if c != 'o0_row']
assert len(cols) == 1, omap.columns
o2e = dict(zip(omap.o0_row.to_numpy(), omap[cols[0]].to_numpy()))
missing = [int(x) for x in k.rell_row_O0 if int(x) not in o2e]
assert not missing, f'{len(missing)} ablation rows without an EIR fused row'
rows = [int(o2e[int(x)]) for x in k.rell_row_O0]
pool = load_from_disk(str(src / 'test_final_set/train_dataset_pool'))
sub = pool.select(rows)
bad = int(sum(a != b for a, b in zip(sub['function_name'], k.function_name)))
binc = 'binary_name' if 'binary_name' in sub.column_names else None
badb = int(sum(a != b for a, b in zip(sub[binc], k.bin))) if binc else -1
assert bad == 0 and badb <= 0, f'{bad} name / {badb} binary mismatches'
out.mkdir(parents=True, exist_ok=True)
sub.save_to_disk(str(out / 'eir'))
np.save(out / 'pool_rows.npy', abl)
chk = np.random.default_rng(0).choice(abl, size=256, replace=False)
oc = load_from_disk(str(Path('/artifact/rell/workspace/data/Coreutils-Oc-fused/test_final_set/train_dataset_pool')))
oc.select(keys.rell_row_Oc.to_numpy()[chk].astype(int).tolist()).save_to_disk(str(out / 'oc_check'))
np.save(out / 'oc_check_rows.npy', chk)
print(f'EIR subset {len(sub)} rows, name mismatches {bad}, binary mismatches {badb}; Oc check subset 256 rows')
