"""Inline ablation: the paired common-function subset of the noinline (main) and the inline test pools.

A function is in the subset when the same (bin, function_name) is in both pools (bin names are identical across the
two builds; clones are already excluded from the inline pool). Singleton groups of the intersection are dropped.
Writes two keys.parquet with IDENTICAL row order (sorted by bin, function_name), so row i is the same function in both
versions and one candidate-list set (sampled once, on the noinline copy) applies to both:
  <out>/noinline/<ds>/keys.parquet   columns of the main pool + pool_row (row in pools/<ds>/keys.parquet)
  <out>/inline/<ds>/keys.parquet     columns of the inline pool + pool_row (row in pools-inline/<ds>/keys.parquet)
  <out>/<ds>_report.json
Methods reuse their pool-level embeddings / features through pool_row; nothing has to be recomputed.
usage: make_common.py <main pools dir> <inline pools dir> <out dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

main_dir, inl_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
GROUP = {'dataset1': ['project', 'library', 'function_name'], 'coreutils': ['program', 'function_name']}
for ds, grp in GROUP.items():
    if not (inl_dir / ds / 'keys.parquet').exists():  # inline pools arrive at different times
        print(ds, 'inline pool not built yet, skipped')
        continue
    a = pd.read_parquet(main_dir / ds / 'keys.parquet')
    b = pd.read_parquet(inl_dir / ds / 'keys.parquet')
    assert not a.duplicated(['bin', 'function_name']).any() and not b.duplicated(['bin', 'function_name']).any()
    common = a[['bin', 'function_name']].merge(b[['bin', 'function_name']], on=['bin', 'function_name'])
    a2 = a.merge(common, on=['bin', 'function_name']).rename(columns={'row': 'pool_row'})
    b2 = b.merge(common, on=['bin', 'function_name']).rename(columns={'row': 'pool_row'})
    rep = {'main_pool': len(a), 'inline_pool': len(b), 'intersection': len(common)}
    size = a2.groupby(grp).bin.transform('size')
    keep = a2.loc[size >= 2, ['bin', 'function_name']]
    a2 = a2.merge(keep, on=['bin', 'function_name']).sort_values(['bin', 'function_name']).reset_index(drop=True)
    b2 = b2.merge(keep, on=['bin', 'function_name']).sort_values(['bin', 'function_name']).reset_index(drop=True)
    assert (a2[['bin', 'function_name']].to_numpy() == b2[['bin', 'function_name']].to_numpy()).all()
    for d in (a2, b2):
        d.insert(0, 'row', np.arange(len(d)))
    rep.update({'after_singleton_drop': len(a2), 'groups': int(a2.groupby(grp).ngroups),
                'per_opt': a2.opt.value_counts().to_dict(), 'per_compiler': a2.compiler.value_counts().to_dict(),
                'share_of_main_pool': round(len(a2) / len(a), 4), 'share_of_inline_pool': round(len(b2) / len(b), 4)})
    for ver, d in (('noinline', a2), ('inline', b2)):
        o = out / ver / ds
        o.mkdir(parents=True, exist_ok=True)
        d.to_parquet(o / 'keys.parquet', index=False)
        np.save(o / 'pool_rows.npy', np.arange(len(d), dtype=np.uint32))
    (out / f'{ds}_report.json').write_text(json.dumps(rep, indent=1))
    print(ds, json.dumps({x: rep[x] for x in ['main_pool', 'inline_pool', 'intersection', 'after_singleton_drop',
                                               'groups', 'share_of_main_pool', 'share_of_inline_pool']}))
