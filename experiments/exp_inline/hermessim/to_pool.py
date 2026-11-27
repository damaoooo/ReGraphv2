#!/usr/bin/env python3
"""S6: HermesSim embeddings (one per row of the inference CSV) -> L2-normalized float32 array indexed by pool row
(rows of pools/<dataset>/keys.parquet), zero for pool rows without an embedding (as ~/HermesSim-coreutils/scripts/
to_pool.py). Cross-checks every CSV row against keys.parquet (idb_path, and fva = original fva for 'original' or
.re fva for 'Oc'), and writes a json report with the zero-row count.
usage: to_pool.py <dataset1|coreutils> <original|Oc> <emb.pkl> <inference csv> <out.npy>
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ds, v, pkl, csv, out = sys.argv[1:]
keys = pd.read_parquet(Path("/artifact/rell/workspace/exp/pools-inline") / ds / "keys.parquet")
N = len(keys)
with open(pkl, "rb") as f:
    emb = pickle.load(f)
emb = emb.float().numpy() if isinstance(emb, torch.Tensor) else np.asarray(emb, dtype=np.float32)
df = pd.read_csv(csv)
assert len(df) == len(emb), (len(df), emb.shape)
assert df.pool_row.is_unique and df.pool_row.between(0, N - 1).all()
k = keys.iloc[df.pool_row.to_numpy()]
fcol = "fva" if v == "original" else "re_fva"
norm_hex = lambda s: pd.Series(s).astype(str).str.lower().map(lambda x: hex(int(x, 16))).to_numpy()
id_ok = (k.idb_path.to_numpy() == df.idb_path.to_numpy())
fva_ok = (norm_hex(k[fcol]) == norm_hex(df.fva))
assert np.isfinite(emb).all()
nrm = np.linalg.norm(emb, axis=1, keepdims=True)
E = np.zeros((N, emb.shape[1]), np.float32)
E[df.pool_row.to_numpy()] = emb / nrm.clip(min=1e-12)
n2 = np.linalg.norm(E, axis=1)
assert np.all((np.abs(n2 - 1) < 1e-4) | (n2 == 0))
np.save(out, E)
rep = {"dataset": ds, "variant": v, "pool_rows": N, "csv_rows": len(df), "dim": int(emb.shape[1]),
       "zero_rows": int((n2 == 0).sum()), "raw_zero_norm": int((nrm == 0).sum()),
       "raw_norm_min": float(nrm.min()), "raw_norm_max": float(nrm.max()),
       "idb_path_mismatch": int((~id_ok).sum()), "fva_mismatch": int((~fva_ok).sum()), "fva_column": fcol}
Path(out + ".json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep))
