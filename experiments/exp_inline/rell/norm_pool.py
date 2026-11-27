"""S4: L2-normalize a pool-ordered embedding array (rows = keys.parquet rows) and check its shape.
usage: norm_pool.py <dataset1|coreutils> <in.npy> <out.npy>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ds, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = len(pd.read_parquet(Path("/artifact/rell/workspace/exp/pools-inline") / ds / "keys.parquet", columns=["row"]))
X = np.load(src).astype(np.float32)
assert X.shape[0] == n, (X.shape, n)
norms = np.linalg.norm(X, axis=1)
assert np.isfinite(X).all() and (norms > 0).all()
X /= norms[:, None]
np.save(out, X)
rep = {"dataset": ds, "in": src, "rows": n, "dim": X.shape[1], "raw_norm_min": float(norms.min()), "raw_norm_max": float(norms.max())}
Path(out + ".json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep))
