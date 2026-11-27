"""S11 B: ReLL truncation shares on the ablation rows (pool_rows_r2_eir, 37,130): share of functions whose ReLL BPE token
count (llvm_ir_bpe.json, bos/eos included, untruncated: the rell token_len columns) exceeds 2,048.
O0 / Oc: keys.rell_row_<L> (row of Coreutils-<L>-fused test_final_set) -> (binary_name, function_name) -> coreutils-<L>-rell
token_len. EIR body-first: keys.rell_row_O0 -> eir o0_row_map -> coreutils-EIR-rell token_len_b_bodyfirst.
Writes eir/ablation/trunc_share_rell.{md,json}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

E = Path('/artifact/rell/workspace/exp')
R = Path('/artifact/rell/workspace/data')
keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
k = keys.iloc[abl]
res = {}
for L in ('O0', 'Oc'):
    pool = load_from_disk(str(R / f'Coreutils-{L}-fused/test_final_set/train_dataset_pool')).select_columns(['binary_name', 'function_name'])
    sub = pool.select(k[f'rell_row_{L}'].astype(int).tolist()).to_pandas()
    assert (sub.function_name.to_numpy() == k.function_name.to_numpy()).all(), L
    rell = pd.concat([pd.read_parquet(p, columns=['binary_name', 'function_name', 'token_len'])
                      for p in sorted((R / f'coreutils-{L}-rell/data').glob('*.parquet'))], ignore_index=True)
    m = sub.merge(rell, on=['binary_name', 'function_name'], how='left', validate='one_to_one')
    assert m.token_len.notna().all(), L
    res[L] = m.token_len.to_numpy()
omap = pd.read_parquet(R / 'eir/coreutils-EIR-rell/o0_row_map.parquet')
parts = sorted((R / 'eir/coreutils-EIR-rell/data').glob('*.parquet'))
eir = pd.concat([pd.read_parquet(p, columns=['function_name', 'token_len_b_bodyfirst']) for p in parts], ignore_index=True)
o2r = dict(zip(omap.o0_row.to_numpy(), omap.rell_row.to_numpy()))
rr = np.array([o2r[int(x)] for x in k.rell_row_O0])
assert (eir.function_name.to_numpy()[rr] == k.function_name.to_numpy()).all()
res['EIR bodyfirst'] = eir.token_len_b_bodyfirst.to_numpy()[rr]
out = {lab: {'n': int(len(t)), 'over_2048': int((t > 2048).sum()), 'share': float((t > 2048).mean()),
             'median_tokens': float(np.median(t))} for lab, t in res.items()}
lines = [f'ReLL BPE tokens > 2048 (untruncated, bos/eos included) on the {len(abl)} ablation rows', '',
         '| input | over 2048 | share | median tokens |', '|---|---|---|---|']
lines += [f"| {lab} | {v['over_2048']:,} | {v['share'] * 100:.1f}% | {v['median_tokens']:.0f} |" for lab, v in out.items()]
A = E / 'eir/ablation'
(A / 'trunc_share_rell.md').write_text('\n'.join(lines) + '\n'); (A / 'trunc_share_rell.json').write_text(json.dumps(out, indent=1))
print('\n'.join(lines))
