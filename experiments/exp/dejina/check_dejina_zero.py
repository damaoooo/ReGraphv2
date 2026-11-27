"""Check that every pool row of cpu_seed42_dejina (pool, anchors, positives, negatives) has a non-zero DEJINA embedding."""
import glob
from pathlib import Path

import numpy as np

E = Path('/artifact/rell/workspace/exp')
L = E / 'lists/cpu_seed42_dejina'
bad = 0
for ds in ('dataset1', 'coreutils'):
    pool = np.load(L / ds / 'pool_rows.npy')
    used = [pool]
    for t in ('XA', 'XO', 'XC', 'XM'):
        used += [np.load(L / ds / t / 'anchors.npy'), np.load(L / ds / t / 'positives.npy')]
        used += [np.load(f).ravel() for f in sorted(glob.glob(str(L / ds / t / 'neg_p*.npy')))]
    rows = np.unique(np.concatenate(used))
    for v in ('original', 'Oc'):
        e = np.load(E / f'dejina/emb/{ds}_{v}_pool/full_embeddings.npy', mmap_mode='r')
        z = int((np.abs(e[rows]).sum(1) == 0).sum())
        bad += z
        print(f'{ds} {v}: pool {len(pool)}, rows used by the lists {len(rows)}, zero rows among them {z}')
print('OK' if bad == 0 else f'FAIL: {bad} zero rows')
