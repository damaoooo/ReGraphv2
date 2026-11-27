"""Reference set for checking irnorm on another machine: 200 coreutils texts (100 O0, 100 Oc, incl. the 10
longest Oc texts of the shard) with the sha256 of both normalized forms. Writes reference/reference.jsonl."""
import hashlib
import json
import os
import random

import pyarrow.parquet as pq

from irnorm import normalize

R = "/artifact/rell/workspace/data"
os.makedirs("reference", exist_ok=True)
rnd = random.Random(7)
rows = []
for L in ("O0", "Oc"):
    t = pq.read_table(f"{R}/coreutils-{L}-rell/data/part-00006.parquet",
                      columns=["binary_name", "function_name", "text"]).to_pylist()
    t = [r for r in t if r["text"]]
    pick = rnd.sample(t, 90) + sorted(t, key=lambda r: len(r["text"]))[-10:]
    for r in pick:
        h = lambda s: hashlib.sha256(s.encode()).hexdigest()
        rows.append({"level": L, "binary_name": r["binary_name"], "function_name": r["function_name"],
                     "text": r["text"], "norm_sha256": h(normalize(r["text"])),
                     "normkd_sha256": h(normalize(r["text"], keep_decls=True))})
with open("reference/reference.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "reference rows")
