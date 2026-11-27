"""Tables + cell counts for the 5-level relevel doc (original / MG / O0 / O3 / Oc .re), 4 methods, 2 test pools."""
import json, os, sys
import numpy as np
S = '/artifact/rell/workspace/exp/scores/cpu_seed42'
TIERS = ['original', 'MG', 'O0', 'O3', 'Oc']
CELLS = [(p, x) for p in ('p100', 'p10000') for x in ('XA', 'XO', 'XC', 'XM')]
Q = {'original': 'qwen3emb06b_asm_norm', 'MG': 'qwen3emb06b_mg_re_asm_norm', 'O0': 'qwen3emb06b_o0_re_asm_norm',
     'O3': 'qwen3emb06b_o3_re_asm_norm', 'Oc': 'qwen3emb06b_oc_re_asm_norm'}
def ranks(ds, lab):
    out = []
    for p, x in CELLS:
        r = np.load(f'{S}/{ds}/{lab}/{x}_{p}/ranks.npy').astype(float)
        out.append(((r == 1).mean() * 100, (1 / r).mean() * 100))
    return out
def res(ds, lab):
    r = json.load(open(f'{S}/by_label/{lab}/{ds}/results.json'))['tasks']
    pm = {'p100': 'pool100', 'p10000': 'pool10000'}
    return [(r[x][pm[p]]['R1'], r[x][pm[p]]['MRR']) for p, x in CELLS]
METHODS = [('Catalog1', lambda ds, t: ranks(ds, f'catalog1_{t}')), ('FSS', lambda ds, t: ranks(ds, f'fss_{t}')),
           ('CLAP', lambda ds, t: res(ds, f'clap_zs_{t}')), ('Qwen3-Emb-0.6B', lambda ds, t: res(ds, Q[t]))]
DATA = {ds: {m: {t: f(ds, t) for t in TIERS} for m, f in METHODS} for ds in ('dataset1', 'coreutils')}
# round like the tables, so counts agree with what a reader sees
R = {ds: {m: {t: [(round(a, 1), round(b, 1)) for a, b in v] for t, v in d.items()} for m, d in dd.items()} for ds, dd in DATA.items()}
json.dump(R, open('/artifact/rell/workspace/exp/mgen/relevel5.json', 'w'))
def cnt(m, a, b, op):
    n = tot = 0; ex = []
    for ds in R:
        for i, (p, x) in enumerate(CELLS):
            va, vb = R[ds][m][a][i][0], R[ds][m][b][i][0]
            tot += 1
            if op(va, vb): n += 1
            else: ex.append(f'{ds} {x} {p} {va} vs {vb}')
    return n, tot, ex
gt = lambda u, v: u > v
for m, _ in METHODS:
    for a, b in [('O0', 'MG'), ('MG', 'original'), ('Oc', 'O3'), ('Oc', 'O0'), ('O0', 'original'), ('Oc', 'original'), ('O3', 'original')]:
        n, tot, ex = cnt(m, a, b, gt)
        print(f'{m:16s} {a}>{b}: {n}/{tot}  exceptions: {ex[:6]}')
    gaps = [R[ds][m]['O0'][i][0] - R[ds][m]['MG'][i][0] for ds in R for i in range(8)]
    print(f'{m:16s} O0-MG gap {min(gaps):.1f}..{max(gaps):.1f}')
