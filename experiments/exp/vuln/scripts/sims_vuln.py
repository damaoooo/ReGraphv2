"""S12: similarity of every query row to every candidate row of its target, for one arm and one method, written in the
sims.npz layout of gmn_vuln.py ("<target>|<qarch>|<func>|rows" / "|scores").

Semantics as in scoring (baselines/scripts/score.py): vectors fp32 cosine (embeddings as given, then
l2-normalised); FSS author 128-bit Hamming (similarity = 128 - popcount of the xor of the two 64-bit words);
Catalog1 author set Jaccard. Features: a directory with functions.csv (full_pool_index = row, ...) and
embeddings.npy | fss.npy | the Catalog arrays (prepare_signatures / s2v_embeddings layouts).
usage: sims_vuln.py <vector|fss|catalog1> <features dir> <output dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
method, feat, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
funcs = pd.read_csv(feat / 'functions.csv')
index = {int(r): i for i, r in enumerate(funcs.full_pool_index)}
assert len(index) == len(funcs)
if method == 'vector':
    emb = np.load(feat / 'embeddings.npy').astype(np.float32)
    assert len(emb) == len(funcs)
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    sim = lambda q, c: emb[c] @ emb[q]  # noqa: E731
elif method == 'fss':
    w = np.load(feat / 'fss.npy')
    pop = np.vectorize(lambda x: bin(int(x)).count('1'), otypes=[np.int64])
    sim = lambda q, c: (128 - pop(w[c, 0] ^ w[q, 0]) - pop(w[c, 1] ^ w[q, 1])).astype(np.float32)  # noqa: E731
else:
    off, val = np.load(feat / 'offsets.npy'), np.load(feat / 'values.npy')
    sets = [set(val[off[i]:off[i + 1]].tolist()) for i in range(len(off) - 1)]
    sim = lambda q, c: np.array([len(sets[q] & sets[j]) / len(sets[q] | sets[j]) for j in c], dtype=np.float32)  # noqa: E731
rows = pd.read_csv(V / 'pool/rows.csv', keep_default_na=False)
searches = pd.read_csv(V / 'pool/searches.csv')
res = {}
for s in searches.itertuples():
    q = rows[(rows.role == 'query') & (rows.qarch == s.qarch) & (rows.func_name == s.func_name)].row.tolist()
    if len(q) != 1 or q[0] not in index:
        continue
    cand = np.array([r for r in rows[(rows.role == 'candidate') & (rows.target == s.target)].row if r in index])
    key = f'{s.target}|{s.qarch}|{s.func_name}'
    res[key + '|rows'] = cand
    res[key + '|scores'] = np.asarray(sim(index[q[0]], np.array([index[r] for r in cand])), dtype=np.float32)
out.mkdir(parents=True, exist_ok=True)
np.savez(out / 'sims.npz', **res)
print(method, feat, 'searches', len(res) // 2)
