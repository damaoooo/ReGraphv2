"""End-to-end check of compute_dist_norm.py + summarize_norm.py on a tiny mock of the irsim layout (local).

Mock: texts from one coreutils rell shard at O0 and Oc written as <text>/<L>/<module>.parquet; two pairs dirs
(v1: XO/XM/NEG, v2: XA/XC/NEG; kinds only roughly right - this tests plumbing, not numbers).
"""
import os
import random
import shutil
import subprocess
import sys

import pandas as pd
import pyarrow.parquet as pq

R = "/artifact/rell/workspace/data"
M = "/artifact/rell/workspace/exp/irnorm/mock"
PY = sys.executable
shutil.rmtree(M, ignore_errors=True)
for L in ("O0", "Oc"):
    t = pq.read_table(f"{R}/coreutils-{L}-rell/data/part-00003.parquet",
                      columns=["binary_name", "function_name", "text"]).to_pandas()
    for b, g in t.groupby("binary_name"):
        os.makedirs(os.path.dirname(f"{M}/text/{L}/{b}"), exist_ok=True)
        g[["function_name", "text"]].to_parquet(f"{M}/text/{L}/{b}.parquet")
uni = t[["binary_name", "function_name"]].rename(columns={"binary_name": "module"}).reset_index(drop=True)
uni["fid"] = range(len(uni))
uni["key"] = uni.module.str.split("_", n=1).str[1] + "/" + uni.function_name
rnd = random.Random(1)
groups = [g.fid.tolist() for _, g in uni.groupby("key") if len(g) > 1]
rows = []
for d, kinds in (("v1", ("XO", "XM")), ("v2", ("XA", "XC"))):
    pr = []
    for k in kinds:
        for _ in range(200):
            i, j = rnd.sample(rnd.choice(groups), 2)
            pr.append((i, j, k))
    for _ in range(200):
        i, j = rnd.sample(range(len(uni)), 2)
        pr.append((i, j, "NEG"))
    os.makedirs(f"{M}/{d}", exist_ok=True)
    uni[["fid", "module", "function_name"]].to_parquet(f"{M}/{d}/universe.parquet")
    pd.DataFrame([(n, i, j, k, True) for n, (i, j, k) in enumerate(pr)],
                 columns=["pair", "i", "j", "kind", "dist"]).to_parquet(f"{M}/{d}/pairs_hash.parquet")
env = dict(os.environ, IRSIM_TEXT=f"{M}/text")
here = os.path.dirname(os.path.abspath(__file__))
for d in ("v1", "v2"):
    for L in ("O0", "Oc"):
        subprocess.run([PY, f"{here}/compute_dist_norm.py", "--pairs-dir", f"{M}/{d}", "--out-dir", f"{M}/out_{d}",
                        "--level", L, "--workers", "8"], env=env, check=True)
subprocess.run([PY, f"{here}/summarize_norm.py", "--v1-pairs", f"{M}/v1", "--v1-dist", f"{M}/out_v1",
                "--v2-pairs", f"{M}/v2", "--v2-dist", f"{M}/out_v2", "--out", f"{M}/summary", "--dataset", "mock",
                "--levels", "O0,Oc"], check=True)
assert sorted(os.listdir(f"{M}/v1")) == ["pairs_hash.parquet", "universe.parquet"], "pairs dir was written"
print("E2E OK")
