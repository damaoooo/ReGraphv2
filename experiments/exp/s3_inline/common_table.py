"""Inline ablation, paired comparison on the common-function subset: noinline vs inline, same functions, same lists.
Cells: R@1 (%) noinline -> inline. GMN is Pool100 only. DEJINA* uses its own common lists (pseudocode failures removed). Reads scores/cpu_seed42_inline_common/{noinline,inline}/.
usage: common_table.py <dataset> [pool 10000|100]
"""
import json
import sys
from pathlib import Path

import numpy as np

S = Path('/artifact/rell/workspace/exp/scores/cpu_seed42_inline_common')
ds = sys.argv[1]
pool = sys.argv[2] if len(sys.argv) > 2 else '10000'
TASKS = ['XA', 'XO', 'XC', 'XM']
ROWS = [('Catalog1', 'original', 'sig', 'catalog1_original'), ('Catalog1', 'Oc .re', 'sig', 'catalog1_Oc'),
        ('FSS', 'original', 'sig', 'fss_original'), ('FSS', 'Oc .re', 'sig', 'fss_Oc'),
        ('Qwen 0.6B', 'asm', 'emb', 'qwen3emb06b_asm_norm'), ('Qwen 0.6B', 'Oc IR', 'emb', 'qwen3emb06b_oc_ir_canon'),
        ('Qwen 4B', 'asm', 'emb', 'qwen3emb4b_asm_norm'), ('Qwen 4B', 'Oc IR', 'emb', 'qwen3emb4b_oc_ir_canon'),
        ('CLAP', 'original', 'emb', 'clap_zs_original'), ('CLAP', 'Oc .re', 'emb', 'clap_zs_Oc'),
        ('GMN', 'original', 'sig', 'gmn_original'), ('GMN', 'Oc .re', 'sig', 'gmn_Oc'),
        ('GNN-s2v', 'original', 'sig', 's2v_original'), ('GNN-s2v', 'Oc .re', 'sig', 's2v_Oc'),
        ('Asm2vec', 'original', 'sig', 'asm2vec_original'), ('Asm2vec', 'Oc .re', 'sig', 'asm2vec_Oc'),
        ('ReLL', 'Oc IR', 'emb', 'rell_Oc'),
        ('HermesSim', 'original', 'emb', 'hermessim_original'), ('HermesSim', 'Oc .re', 'emb', 'hermessim_Oc'),
        ('DEJINA*', 'original', 'emb', 'dejina_zs_original'), ('DEJINA*', 'Oc .re', 'emb', 'dejina_zs_Oc')]


def r1(ver, kind, lab, task):
    if kind == 'sig':
        f = S / ver / ds / lab / f'{task}_p{pool}' / 'ranks.npy'
        return float((np.load(f) == 1).mean() * 100) if f.exists() else None
    f = S / ver / lab / ds / 'results.json'
    return json.load(open(f))['tasks'][task][f'pool{pool}']['R1'] if f.exists() else None


print(f'| method | input | ' + ' | '.join(TASKS) + ' |')
print('|---|---|' + '---:|' * len(TASKS))
for m, inp, kind, lab in ROWS:
    cells = []
    for t in TASKS:
        a, b = r1('noinline', kind, lab, t), r1('inline', kind, lab, t)
        fmt = lambda v: '—' if v is None else f'{v:.1f}'
        cells.append(f'{fmt(a)} → {fmt(b)}')
    if all(c == '— → —' for c in cells):
        continue
    print(f'| {m} | {inp} | ' + ' | '.join(cells) + ' |')
