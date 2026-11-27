"""S5: index Asm2vec inference embeddings of one pool for score.py (vector method), like prepare_cu_asm2vec.py.

Vectors are L2-normalized (Asm2vec compares by cosine). Rows = pool rows (keys `row`) keyed by (idb_path, fva) of
this input (original fva / Oc re_fva). Every pool row must have an embedding.
usage: prepare_asm2vec.py <embeddings.csv> <keys.csv> <original|Oc> <out dir>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


src, keys_path, v, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
keys = pd.read_csv(keys_path, dtype=str, keep_default_na=False)
col = 'fva' if v == 'original' else 're_fva'
f = pd.DataFrame({'full_pool_index': keys.row.astype(int), 'idb_path': keys.idb_path, 'fva': keys[col].str.lower()})
emb = pd.read_csv(src, dtype=str)
emb['fva'] = emb.fva.str.lower()
assert not emb.duplicated(['idb_path', 'fva']).any()
emb = emb.set_index(['idb_path', 'fva']).embeddings
idx = pd.MultiIndex.from_frame(f[['idb_path', 'fva']])
missing = int((~idx.isin(emb.index)).sum())
if missing:
    raise ValueError(f'{missing} pool rows without an Asm2vec embedding')
vec = np.array([np.array(s.split(';'), dtype=np.float32) for s in emb.loc[idx]])
norm = np.linalg.norm(vec, axis=1, keepdims=True)
assert (norm > 0).all() and np.isfinite(vec).all()
vec /= norm
out.mkdir(parents=True, exist_ok=True)
f.to_csv(out / 'functions.csv', index=False)
np.save(out / 'embeddings.npy', vec)
(out / 'complete.json').write_text(json.dumps({
    'method': 'asm2vec (author inference embeddings, L2-normalized -> cosine)', 'variant': v,
    'source_sha256': sha(src), 'functions': len(f), 'dimension': int(vec.shape[1]),
    'function_list_sha256': sha(out / 'functions.csv'), 'embedding_sha256': sha(out / 'embeddings.npy')}, indent=2) + '\n')
print(v, 'rows', len(f), 'dim', vec.shape[1])
