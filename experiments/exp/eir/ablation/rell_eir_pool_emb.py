"""S11 B: turn the ReLL embeddings of the EIR ablation subset (rell_eir_subset.py order = pool_rows.npy) into a pool-sized
array in keys.parquet row order (45,707 x dim; rows outside the ablation pool stay 0 and are never referenced by the
cpu_seed42_eir lists), L2-normalized like build_pool_emb.py. Also checks the Oc model: the 256 oc_check rows embedded
with the local Oc model must match the existing rell/emb/coreutils_Oc_pool.npy rows (min cosine printed, must be > 0.999).
usage: rell_eir_pool_emb.py <subset_dir> <eir_emb.npy> <out_pool.npy> [<oc_check_emb.npy>]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sub, emb, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
E = Path('/artifact/rell/workspace/exp')
n = len(pd.read_parquet(E / 'pools/coreutils/keys.parquet', columns=['row']))
rows = np.load(sub / 'pool_rows.npy')
X = np.load(emb).astype(np.float32)
assert X.shape[0] == len(rows) and np.isfinite(X).all(), X.shape
X /= np.linalg.norm(X, axis=1, keepdims=True)
P = np.zeros((n, X.shape[1]), dtype=np.float32)
P[rows] = X
np.save(out, P)
meta = {'rows': int(len(rows)), 'pool_size': n, 'dim': int(X.shape[1]), 'source': str(emb)}
if len(sys.argv) > 4:
    C = np.load(sys.argv[4]).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    ref = np.load(E / 'rell/emb/coreutils_Oc_pool.npy', mmap_mode='r')[np.load(sub / 'oc_check_rows.npy')]
    cos = (C * ref).sum(1)
    meta['oc_check_min_cos'] = float(cos.min())
    assert cos.min() > 0.999, f'Oc model does not reproduce the existing embeddings: min cos {cos.min()}'
Path(str(out) + '.json').write_text(json.dumps(meta, indent=1))
print(meta)
