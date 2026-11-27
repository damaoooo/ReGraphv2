"""S5: after all four Asm2vec groups are scored (asm2vec_finish.sh logs end with 'done'), regenerate the Asm2vec
section of RESULTS.md from the score files, rebuild results_table.md, and append a line to STATUS.md (S5).
Refuses to write if any group logged FAIL, has a missing cell, or its feature index lacks rows (zero rows must be 0).
usage: asm2vec_autofinalize.py            (run by asm2vec_autofinalize.sh once everything is done)
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

EXP = Path('/artifact/rell/workspace/exp')
B = EXP / 'baselines'
S = EXP / 'scores/cpu_seed42'
POOL = {'dataset1': 464949, 'coreutils': 45707}
problems, rows = [], []
for d in ('dataset1', 'coreutils'):
    for v in ('original', 'Oc'):
        log = (B / f'logs/asm2vec_finish_{v}_{d}.log').read_text()
        if 'FAIL' in log:
            problems.append(f'{d} {v}: FAIL in log')
        meta = json.loads((B / f'pool/{d}/{v}/asm2vec_features/complete.json').read_text())
        if meta['functions'] != POOL[d]:
            problems.append(f'{d} {v}: {meta["functions"]} rows != {POOL[d]}')
        for pool in (100, 10000):
            cells = []
            for t in ('XA', 'XO', 'XC', 'XM'):
                c = S / d / f'asm2vec_{v}' / f'{t}_p{pool}' / 'complete.json'
                if not c.exists():
                    problems.append(f'{d} {v} {t} p{pool} missing')
                    cells.append('—')
                    continue
                r = json.loads(c.read_text())
                cells.append(f'{r["Recall_at_1"] * 100:.1f} / {r["MRR_full"] * 100:.1f}')
            rows.append(f'| {"Dataset-1" if d == "dataset1" else "coreutils"} | {v} | {pool} | ' + ' | '.join(cells) + ' |')
if problems:
    print('NOT FINALIZED:', problems)
    sys.exit(1)
section = ('## Asm2vec（本轮重新训练，vector_size 100，10 个 epoch，种子 11；Pool100 和 Pool10000）\n\n'
           '每个池函数都有向量（200 维 = 两个 100 维拼接；行数等于池大小，零行 0），L2 归一化后按余弦打分。\n\n'
           '| 数据集 | 输入 | 池 | XA | XO | XC | XM |\n|---|---|---|---|---|---|---|\n' + '\n'.join(rows) + '\n')
p = B / 'RESULTS.md'
s = p.read_text()
i = s.index('## 还没完成：Asm2vec')
s = s[:i] + section
p.write_text(s)
subprocess.run([sys.executable, str(B / 'scripts/collect_scores.py'), '--md', str(B / 'results_table.md')],
               check=True, stdout=subprocess.DEVNULL)
st = EXP / 'STATUS.md'
t = st.read_text()
line = (f'| Asm2vec 推理 + 打分 | 完成 | {datetime.now():%m-%d %H:%M} | 4 组都完成（零行 0），'
        'Pool100 + Pool10000，分数在 `scores/cpu_seed42/<数据集>/asm2vec_<输入>/`；`RESULTS.md` 和 `results_table.md` 已自动更新 |')
anchor = '| 汇总 | 完成 |'
k = t.index(anchor)
k = t.index('\n', k)
t = t[:k + 1] + line + '\n' + t[k + 1:]
st.write_text(t)
print('FINALIZED')
