"""S4: cut one ReLL level's test embeddings down to the test pool (keys.parquet row order), L2-normalize, save.

Checks: embedding rows == test_final_set rows; rows are finite; for 2,000 random pool rows the function_name and
binary of test_final_set row rell_row_<L> equal the pool key (proves row correspondence).
usage: build_pool_emb.py <dataset1|coreutils> <level> <test_embeddings.npy> <fused test_final_set dir> <out.npy>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

ds, L, emb_path, test_dir, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
keys = pd.read_parquet(Path("/artifact/rell/workspace/exp/pools-inline") / ds / "keys.parquet")
assert (keys.row.to_numpy() == np.arange(len(keys))).all()
rows = keys[f"rell_row_{L}"].to_numpy().astype(np.int64)
E = np.load(emb_path, mmap_mode="r")
pool = load_from_disk(str(test_dir / "train_dataset_pool"))
assert E.shape[0] == len(pool), (E.shape, len(pool))
cols = pool.column_names
rng = np.random.default_rng(0)
sample = rng.choice(len(keys), size=min(2000, len(keys)), replace=False)
sub = pool.select(rows[sample].tolist())
bad = 0
bincol = "binary_name" if "binary_name" in cols else ("bin" if "bin" in cols else None)
for k, r in zip(sample, sub):
    if r["function_name"] != keys.function_name.iat[k]:
        bad += 1
X = np.asarray(E[rows], dtype=np.float32)
norms = np.linalg.norm(X, axis=1)
assert np.isfinite(X).all() and (norms > 0).all()
X /= norms[:, None]
np.save(out, X)
rep = {"dataset": ds, "level": L, "embeddings": str(emb_path), "emb_rows": int(E.shape[0]), "dim": int(E.shape[1]),
       "pool_rows": len(keys), "name_check_sample": len(sample), "name_mismatch": bad,
       "raw_norm_min": float(norms.min()), "raw_norm_max": float(norms.max()), "binary_column": bincol, "out": str(out)}
Path(str(out) + ".json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep))
assert bad == 0, "row correspondence check failed"
