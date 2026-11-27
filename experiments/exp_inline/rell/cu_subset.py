"""S4 coreutils: select the pool rows (keys.parquet rell_row_<L>, in pool-row order) of Coreutils-<L>-fused into
an HF dataset, so only the 45,707 pool functions are embedded. Checks function_name against the pool key.
usage: cu_subset.py <level> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

L, out = sys.argv[1], Path(sys.argv[2])
keys = pd.read_parquet(Path("/artifact/rell/workspace/exp/pools-inline/coreutils/keys.parquet"))
rows = keys[f"rell_row_{L}"].to_numpy().astype(np.int64)
pool = load_from_disk(str(Path(f"/artifact/rell/workspace/data/Coreutils-inline-{L}-fused/test_final_set/train_dataset_pool")))
sub = pool.select(rows.tolist())
names = sub["function_name"]
bad = int(sum(a != b for a, b in zip(names, keys.function_name)))
assert bad == 0, f"{bad} name mismatches"
sub.save_to_disk(str(out))
print(f"coreutils {L}: {len(sub)} rows, name mismatches {bad}")
