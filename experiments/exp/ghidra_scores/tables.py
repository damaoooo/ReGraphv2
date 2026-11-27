"""Ghidra-frontend ablation next to the Hex-Rays one: 4 methods x {original, Hex-Rays MG/O0/O3/Oc, Ghidra GMG/GO0/GO3/GOc}.
Cells R@1/MRR (%) on the frozen cpu_seed42 lists; rows without a function in a .re are scored as misses (as for MG).
usage: tables.py <dataset> [dataset ...]   -> markdown on stdout, numbers in ghidra_scores/ghidra5_<ds>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

S = Path('/artifact/rell/workspace/exp/scores/cpu_seed42')
OUT = Path(__file__).resolve().parent
TIERS = ['original', 'MG', 'O0', 'O3', 'Oc', 'GMG', 'GO0', 'GO3', 'GOc']
NAME = {'original': 'original', 'MG': 'HR MG', 'O0': 'HR O0', 'O3': 'HR O3', 'Oc': 'HR Oc',
        'GMG': 'Ghidra MG', 'GO0': 'Ghidra O0', 'GO3': 'Ghidra O3', 'GOc': 'Ghidra Oc'}
TASKS = ['XA', 'XO', 'XC', 'XM']
Q = {'original': 'qwen3emb06b_asm_norm', 'Oc': 'qwen3emb06b_oc_re_asm_norm'}


def qlabel(t):
    return Q.get(t, f'qwen3emb06b_{t.lower()}_re_asm_norm')


def ranks(ds, lab, p, x):
    f = S / ds / lab / f'{x}_{p}' / 'ranks.npy'
    if not f.exists():
        return None
    r = np.load(f).astype(float)
    return (r == 1).mean() * 100, (1 / r).mean() * 100


def res(ds, lab, p, x):
    f = S / 'by_label' / lab / ds / 'results.json'
    if not f.exists():
        return None
    r = json.load(open(f))['tasks'][x][{'p100': 'pool100', 'p10000': 'pool10000'}[p]]
    return r['R1'], r['MRR']


METHODS = [('Catalog1', lambda ds, t, p, x: ranks(ds, f'catalog1_{t}', p, x)),
           ('FSS', lambda ds, t, p, x: ranks(ds, f'fss_{t}', p, x)),
           ('CLAP', lambda ds, t, p, x: res(ds, f'clap_zs_{t}', p, x)),
           ('Qwen3-Emb-0.6B', lambda ds, t, p, x: res(ds, qlabel(t), p, x))]

for ds in sys.argv[1:]:
    data = {m: {t: {p: {x: f(ds, t, p, x) for x in TASKS} for p in ('p100', 'p10000')} for t in TIERS} for m, f in METHODS}
    (OUT / f'ghidra5_{ds}.json').write_text(json.dumps(data, indent=1))
    for p in ('p10000', 'p100'):
        print(f'\n### {ds}, Pool{p[1:]}: R@1/MRR (%)\n')
        print('| method | input | ' + ' | '.join(TASKS) + ' |')
        print('|---|---|' + '---|' * len(TASKS))
        for m, _ in METHODS:
            for t in TIERS:
                cells = []
                for x in TASKS:
                    v = data[m][t][p][x]
                    cells.append('—' if v is None else f'{v[0]:.1f}/{v[1]:.1f}')
                print(f'| {m} | {NAME[t]} | ' + ' | '.join(cells) + ' |')
