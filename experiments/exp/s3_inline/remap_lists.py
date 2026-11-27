"""Inline ablation: re-express the common-subset candidate lists in the row space of a full pool.

The common lists (lists/cpu_seed42_inline_common/<ds>) index pools-common/<ver>/<ds>/keys.parquet; its column pool_row
is the row of the same function in that version's full pool. Mapping every anchor / positive / negative through pool_row
gives lists that index the FULL pool directly, so every existing scorer and every embedding / feature already computed
on the full pool works unchanged (score_candidates.py, baselines score.py with the pool's keys).
Written: <out>/<ds>/{XA,XO,XC,XM}/*.npy (same file names, uint32), pool_rows.npy (= the subset's full-pool rows),
summary.json (copied), MANIFEST.json (complete, protocol, provenance, sha256 of every file).
usage: remap_lists.py <common lists root> <pools-common/<ver>> <out root> <protocol name>
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, pc, out, proto = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for ds_dir in sorted(p for p in src.iterdir() if p.is_dir() and (p / 'MANIFEST.json').exists()):
    ds = ds_dir.name
    if (out / ds).exists():  # already remapped (subsets arrive at different times)
        print(ds, 'already remapped, skipped'); continue
    keys = pd.read_parquet(pc / ds / 'keys.parquet')
    assert (keys.row.to_numpy() == np.arange(len(keys))).all()
    m = keys.pool_row.to_numpy().astype(np.uint32)
    o = out / ds
    o.mkdir(parents=True, exist_ok=False)
    for f in sorted(ds_dir.rglob('*.npy')):
        rel = f.relative_to(ds_dir)
        (o / rel).parent.mkdir(parents=True, exist_ok=True)
        if rel.name == 'pool_rows.npy':
            np.save(o / rel, m[np.load(f).astype(np.int64)])
        else:
            np.save(o / rel, m[np.load(f).astype(np.int64)].astype(np.uint32))
    shutil.copy(ds_dir / 'summary.json', o / 'summary.json')
    files = {str(f.relative_to(o)): sha(f) for f in sorted(o.rglob('*')) if f.is_file()}
    (o / 'MANIFEST.json').write_text(json.dumps({
        'subset': ds, 'complete': True, 'protocol': {'name': proto},
        'derived_from': {'lists': str(ds_dir), 'lists_manifest_sha256': sha(ds_dir / 'MANIFEST.json'),
                         'keys': str(pc / ds / 'keys.parquet'), 'keys_sha256': sha(pc / ds / 'keys.parquet'),
                         'rule': 'row -> pool_row of the common keys'},
        'files': files}, indent=1))
    print(ds, 'remapped', len(files) - 1, 'files; subset rows', len(m))
