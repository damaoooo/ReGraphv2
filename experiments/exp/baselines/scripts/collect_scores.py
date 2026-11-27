"""S5: collect every finished baseline score under scores/cpu_seed42 into one table (and timing).
usage: collect_scores.py [--md out.md]"""
import json
import sys
from pathlib import Path

S = Path('/artifact/rell/workspace/exp/scores/cpu_seed42')
rows = []
for c in sorted(S.glob('*/*/*_p*/complete.json')):
    d = json.loads(c.read_text())
    dataset, method, tp = c.parts[-4], c.parts[-3], c.parts[-2]
    task, pool = tp.split('_p')
    rows.append((dataset, method, task, int(pool), d['Recall_at_1'] * 100, d['MRR_full'] * 100, d.get('seconds', 0), d['queries']))
for r in rows:
    print(f'{r[0]:10s} {r[1]:22s} {r[2]} p{r[3]:<6d} R@1 {r[4]:6.2f} MRR {r[5]:6.2f} {r[6]:8.1f}s n={r[7]}')
if '--md' in sys.argv:
    import collections
    out = Path(sys.argv[sys.argv.index('--md') + 1])
    t = collections.defaultdict(dict)
    for ds, m, task, pool, r1, mrr, _, _ in rows:
        t[(ds, m, pool)][task] = (r1, mrr)
    lines = ['| 数据集 | 方法_输入 | 池 | XA | XO | XC | XM |', '|---|---|---|---|---|---|---|']
    for (ds, m, pool), v in sorted(t.items()):
        cell = lambda k: f'{v[k][0]:.1f} / {v[k][1]:.1f}' if k in v else '—'
        lines.append(f'| {ds} | {m} | {pool} | ' + ' | '.join(cell(k) for k in ['XA', 'XO', 'XC', 'XM']) + ' |')
    out.write_text('\n'.join(lines) + '\n')
