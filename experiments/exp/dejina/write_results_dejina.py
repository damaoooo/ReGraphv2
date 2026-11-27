"""Write dejina/RESULTS_dejina.md from the cpu_seed42_dejina score files (no hand-typed numbers)."""
import json
from pathlib import Path

E = Path('/artifact/rell/workspace/exp')
S = E / 'scores/cpu_seed42_dejina/by_label'
INP = {'original': '原始二进制的伪代码', 'Oc': 'Oc .re 的伪代码'}
out = ['# DEJINA 零样本，cpu_seed42_dejina（R@1 / MRR，%）', '',
       '- 模型：DEJINA checkpoint（jina-embeddings-v2-base-code 微调版），不训练；mean pooling，最长 1024 个 token，L2 归一化。',
       '- 输入：Hex-Rays 伪代码 `tag_remove(str(cfunc))`（`DECOMP_NO_CACHE`），Cluster 从 S2 的 IDB 导出（Lumina 关闭），'
       '去符号和 CLAP 用同一份名字表（S7 的 keep/）。数据：`~/Downloads/rell/workspace/data/dejina-pseudo/`。',
       '- 列表：`cpu_seed42_dejina`，即 r2 池去掉 DEJINA 反编译失败的函数（Dataset-1 464,584 个，coreutils 45,647 个）。'
       '池里每个函数两种输入都有 embedding，0 个零行（`check_dejina_zero.py`）。',
       '- 打分：`score_candidates.py`（sha256 `1866e945…`），fp32，本机 5090。每格 "R@1 / MRR"，左边 Pool100，右边 Pool10000。', '']
for ds in ('dataset1', 'coreutils'):
    out += [f'## {ds}', '', '| 输入 | XA | XO | XC | XM |', '|---|---|---|---|---|']
    for v in ('original', 'Oc'):
        r = json.loads((S / f'dejina_zs_{v}' / ds / 'results.json').read_text())
        assert r['protocol'] == 'cpu_seed42_dejina' and r['subset'] == ds
        cells = []
        for t in ('XA', 'XO', 'XC', 'XM'):
            x = r['tasks'][t]
            a, b = x['pool100'], x['pool10000']
            cells.append(f"{a['R1']:.1f} / {a['MRR']:.1f} \\| {b['R1']:.1f} / {b['MRR']:.1f}")
        out.append(f'| {INP[v]} | ' + ' | '.join(cells) + ' |')
    q = json.loads((S / 'dejina_zs_original' / ds / 'results.json').read_text())['tasks']
    out += ['', 'query 数：' + '，'.join(f"{t} {q[t]['queries']:,}" for t in ('XA', 'XO', 'XC', 'XM')), '']
(E / 'dejina/RESULTS_dejina.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
