"""S11 B: verify that rell/models/O0 (used for rell_O0_EIR) reproduces the existing coreutils O0 pool embeddings
(rell/emb/coreutils_O0_pool.npy, made on a remote host). usage:
  o0_check.py make <out_dir>              -> <out_dir>/o0_check (256 rows of Coreutils-O0-fused) + o0_check_rows.npy
  o0_check.py compare <out_dir> <emb.npy> -> min cosine, must be > 0.999; result in <out_dir>/o0_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

E = Path('/artifact/rell/workspace/exp')
mode, out = sys.argv[1], Path(sys.argv[2])
if mode == 'make':
    from datasets import load_from_disk
    keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
    abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
    chk = np.random.default_rng(1).choice(abl, size=256, replace=False)
    pool = load_from_disk('/artifact/rell/workspace/data/Coreutils-O0-fused/test_final_set/train_dataset_pool')
    pool.select(keys.rell_row_O0.to_numpy()[chk].astype(int).tolist()).save_to_disk(str(out / 'o0_check'))
    np.save(out / 'o0_check_rows.npy', chk)
else:
    C = np.load(sys.argv[3]).astype(np.float32)
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    ref = np.load(E / 'rell/emb/coreutils_O0_pool.npy', mmap_mode='r')[np.load(out / 'o0_check_rows.npy')]
    cos = (C * ref).sum(1)
    r = {'rows': int(len(cos)), 'min_cos': float(cos.min()), 'mean_cos': float(cos.mean())}
    (out / 'o0_check.json').write_text(json.dumps(r, indent=1))
    print(r)
    assert cos.min() > 0.999, r
