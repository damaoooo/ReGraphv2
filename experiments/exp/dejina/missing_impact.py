"""How many cpu_seed42 queries touch a pool row whose pseudo-code failed to decompile (no DEJINA embedding)?
Counts per dataset / task / pool size: queries whose anchor or positive is missing, and queries with >= 1 missing negative."""
import glob
import json
from pathlib import Path

import numpy as np

E = Path('/artifact/rell/workspace/exp')
X = Path('/artifact/rell/workspace/data/dejina-pseudo')
for ds in ('dataset1', 'coreutils'):
    miss = set()
    for v in ('original', 'Oc'):
        for f in sorted((X / v).glob(f'{ds}_*.jsonl')):
            for l in f.read_text().splitlines():
                r = json.loads(l)
                if 'code' not in r:
                    miss.add(r['i'])
    m = np.array(sorted(miss), dtype=np.int64)
    print(f'{ds}: rows missing in original or Oc: {len(m)}')
    L = E / 'lists/cpu_seed42' / ds
    for t in ('XA', 'XO', 'XC', 'XM'):
        a, p = np.load(L / t / 'anchors.npy'), np.load(L / t / 'positives.npy')
        ap = np.isin(a, m) | np.isin(p, m)
        line = f'  {t}: queries {len(a)}, anchor/positive missing {int(ap.sum())}'
        for P in (100, 10000):
            negs = sorted(glob.glob(str(L / t / f'neg_p{P}_*.npy')))
            hit = np.concatenate([np.isin(np.load(n), m).any(1) for n in negs])
            line += f'; pool {P}: >=1 missing negative {int(hit.sum())} ({hit.mean() * 100:.2f}%)'
        print(line)
