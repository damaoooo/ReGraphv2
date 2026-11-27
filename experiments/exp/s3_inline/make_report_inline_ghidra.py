"""Report 2026-11-15: inline ablation + Ghidra frontend ablation, IEEEtran PDF (zh + en).
Numbers only from score files: inline -> scores/cpu_seed42_inline_common/{noinline,inline,cross}; Ghidra -> ghidra_scores/ghidra5_<ds>.json.
usage: make_report_inline_ghidra.py   -> docs/REPORT_2026-11-15_{zh,en}.pdf (tex in docs/report_2026-11-15/)
"""
import json
import subprocess
from pathlib import Path

import numpy as np

W = Path('/artifact/rell/workspace')
E = W / 'exp'
SC = E / 'scores/cpu_seed42_inline_common'
OUTD = W / 'docs/report_2026-11-15'
DATE = '2026-11-15'
TASKS = ['XA', 'XO', 'XC', 'XM']
POOLS = ['100', '10000']
DS = {'dataset1': 'Dataset-1', 'coreutils': 'coreutils'}


def sig(ver, ds, lab, t, p):
    f = SC / ver / ds / lab / f'{t}_p{p}' / 'ranks.npy'
    if not f.exists():
        return None
    r = np.load(f).astype(float)
    return (r == 1).mean() * 100, (1 / r).mean() * 100


def emb(ver, ds, lab, t, p):
    f = SC / ver / lab / ds / 'results.json'
    if not f.exists():
        return None
    r = json.load(open(f))['tasks'][t][f'pool{p}']
    return r['R1'], r['MRR']


def queries(lists, ds):
    s = json.load(open(E / 'lists' / lists / ds / 'summary.json'))['tasks']
    return {t: s[t]['queries'] for t in TASKS}


def cell(v, na):
    return na if v is None else f'{v[0]:.1f}/{v[1]:.1f}'


# ---------------------------------------------------------------- inline
# (method, input key, kind, label)
INL = [('GMN', 'orig_bin', 'sig', 'gmn_original'), ('GMN', 'oc_re', 'sig', 'gmn_Oc'),
       ('GNN-s2v', 'orig_bin', 'sig', 's2v_original'), ('GNN-s2v', 'oc_re', 'sig', 's2v_Oc'),
       ('Asm2Vec', 'orig_bin', 'sig', 'asm2vec_original'), ('Asm2Vec', 'oc_re', 'sig', 'asm2vec_Oc'),
       ('FSS', 'orig_bin', 'sig', 'fss_original'), ('FSS', 'oc_re', 'sig', 'fss_Oc'),
       ('Catalog1', 'orig_bin', 'sig', 'catalog1_original'), ('Catalog1', 'oc_re', 'sig', 'catalog1_Oc'),
       ('CLAP', 'orig_asm', 'emb', 'clap_zs_original'), ('CLAP', 'oc_re_asm', 'emb', 'clap_zs_Oc'),
       ('Qwen 0.6B', 'asm', 'emb', 'qwen3emb06b_asm_norm'), ('Qwen 0.6B', 'oc_ir', 'emb', 'qwen3emb06b_oc_ir_canon'),
       ('Qwen 4B', 'asm', 'emb', 'qwen3emb4b_asm_norm'), ('Qwen 4B', 'oc_ir', 'emb', 'qwen3emb4b_oc_ir_canon'),
       ('ReLL', 'oc_ir', 'emb', 'rell_Oc'),
       ('HermesSim', 'orig_bin', 'emb', 'hermessim_original'), ('HermesSim', 'oc_re', 'emb', 'hermessim_Oc'),
       ('DEJINA$^\\ast$', 'orig_pseudo', 'emb', 'dejina_zs_original'), ('DEJINA$^\\ast$', 'oc_pseudo', 'emb', 'dejina_zs_Oc')]

T = {
 'zh': dict(
  title='ReLL 补充实验：内联消融与 Ghidra 前端消融',
  na='不算', method='方法', input='输入', setting='版本', noinl='关内联', inl='开内联',
  orig_bin='原始二进制', oc_re='Oc .re', orig_asm='原始汇编', oc_re_asm='Oc .re 汇编', asm='汇编', oc_ir='Oc IR',
  orig_pseudo='原始伪代码', oc_pseudo='Oc .re 伪代码',
  model='模型', pool='测试池', main_model='主实验模型', inl_model='开内联重训模型',
 ),
 'en': dict(
  title='ReLL supplementary experiments: inlining ablation and Ghidra frontend ablation',
  na='n.c.', method='Method', input='Input', setting='Build', noinl='no-inline', inl='inline',
  orig_bin='original binary', oc_re='Oc .re', orig_asm='original asm', oc_re_asm='Oc .re asm', asm='asm', oc_ir='Oc IR',
  orig_pseudo='original pseudocode', oc_pseudo='Oc .re pseudocode',
  model='Model', pool='Test pool', main_model='main model', inl_model='inline-retrained model',
 )}

TASKDEF = {
 'zh': 'XA：架构族不同，位宽、编译器、版本、优化级别相同；XO：优化级别不同，其余相同；XC：编译器不同（gcc↔clang），优化级别、架构族、位宽相同；XM：同组任意其他构建。',
 'en': 'XA: ISA family differs; bitness, compiler, version and optimization level equal. XO: optimization level differs, all else equal. XC: compiler differs (gcc vs clang); optimization level, ISA family and bitness equal. XM: any other build of the group.'}


def header(L):
    t = T[L]
    h = ('\\toprule\n\\multicolumn{3}{c}{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{x}}}}}' for x in TASKS) + ' \\\\ '
         + ' '.join(f'\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}' for i in range(4)) + '\n'
         + f'\\textbf{{{t["method"]}}} & \\textbf{{{t["input"]}}} & \\textbf{{{t["setting"]}}} & '
         + ' & '.join('\\textbf{100} & \\textbf{10k}' for _ in TASKS) + ' \\\\\n\\midrule\n')
    return h


def inline_table(L, ds):
    t = T[L]
    rows, last = [], None
    for m, inp, kind, lab in INL:
        f = sig if kind == 'sig' else emb
        if last is not None and m != last:
            rows.append('\\midrule')
        for k, ver in enumerate(('noinline', 'inline')):
            cells = []
            for x in TASKS:
                for p in POOLS:
                    cells.append(t['na'] if (m == 'GMN' and p == '10000') else cell(f(ver, ds, lab, x, p), '—'))
            mm = m if (m != last and k == 0) else ''
            ii = t[inp] if k == 0 else ''
            sv = t['noinl'] if ver == 'noinline' else t['inl']
            line = f'{mm} & {ii} & {sv} & ' + ' & '.join(cells) + ' \\\\'
            rows.append(line)
            last = m
    q = queries('cpu_seed42_inline_common', ds)
    n = {'dataset1': ('137,921', '137,708'), 'coreutils': ('28,476', '28,425')}[ds]
    qs = ', '.join(f'{x} {q[x]:,}' for x in TASKS)
    if L == 'zh':
        cap = (f'{DS[ds]} 内联消融：同一批函数在关内联（主实验）和开内联（编译器默认）两版中的检索结果，每格为 R@1/MRR（\\%）。'
               f'测试池是两版的共同子集（同一二进制、同名函数都在两版测试池中，{n[0]} 个函数），两版使用同一套候选列表（种子 42），query 数：{qs}。'
               '“100” 为 1 个正样本 + 99 个负样本的池，“10k” 为 1 + 9,999。每个输入两行：关内联 / 开内联。'
               'GMN、GNN-s2v、Asm2Vec、HermesSim 在每个版本、每种输入上各按作者配置训练一个模型（种子 11）；ReLL 只用 Oc IR，同样在两版上各训练一个；其余方法不训练。'
               f'GMN 需对每一对函数做图匹配，10k 不算。$^\\ast$DEJINA 读 Hex-Rays 伪代码，评测在去掉两版任一侧反编译失败函数后的子集上（{n[1]} 个函数），候选列表单独抽取。' + TASKDEF[L])
    else:
        cap = (f'{DS[ds]} inlining ablation: retrieval on the same functions built without inlining (main experiment) and with compiler-default inlining. Cells are R@1/MRR (\\%). '
               f'The test pool is the common subset of both builds (same binary and function name present in both test pools, {n[0]} functions); both builds use one candidate-list set (seed 42); queries: {qs}. '
               '"100" = 1 positive + 99 negatives, "10k" = 1 + 9,999. Two rows per input: no-inline / inline. '
               'GMN, GNN-s2v, Asm2Vec and HermesSim are trained once per build and input with the authors\' configurations (seed 11); ReLL uses Oc IR only and is trained once per build; all other methods are not trained. '
               f'GMN matches every pair, so 10k is not computed. $^\\ast$DEJINA reads Hex-Rays pseudocode and is evaluated on the subset without decompilation failures in either build ({n[1]} functions) with its own candidate lists. ' + TASKDEF[L])
    lab = f'tab:inl_{ds}'
    return ('\\begin{table*}[!t]\\centering\\footnotesize\n' + f'\\caption{{{cap}}}\\label{{{lab}}}\n'
            '\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lllcccccccc}\n' + header(L) + '\n'.join(rows)
            + '\n\\bottomrule\n\\end{tabular}\\end{adjustbox}\n\\end{table*}\n')


def cross_table(L):
    t = T[L]
    rows = []
    for ds in ('coreutils', 'dataset1'):
        rows.append(f'\\multicolumn{{7}}{{l}}{{\\textbf{{{DS[ds]}}}}} \\\\')
        for V, vin in (('original', t['orig_bin']), ('Oc', t['oc_re'])):
            combos = [(t['main_model'], t['noinl'], 'noinline', f'gmn_{V}'),
                      (t['main_model'], t['inl'], 'cross', f'gmn_main_on_inline_{V}'),
                      (t['inl_model'], t['noinl'], 'cross', f'gmn_inline_on_main_{V}'),
                      (t['inl_model'], t['inl'], 'inline', f'gmn_{V}')]
            for k, (mo, po, ver, lab) in enumerate(combos):
                c = [cell(sig(ver, ds, lab, x, '100'), '—') for x in TASKS]
                rows.append(f'{vin if k == 0 else ""} & {mo} & {po} & ' + ' & '.join(c) + ' \\\\')
            rows.append('\\midrule' if not (ds == 'dataset1' and V == 'Oc') else '')
    if L == 'zh':
        cap = ('GMN 交叉评测：把模型和测试池交叉组合，区分“重训的模型”和“开内联的数据”各自的影响。每格为 R@1/MRR（\\%），共同子集，1 个正样本 + 99 个负样本的池，候选列表同表~\\ref{tab:inl_coreutils}、\\ref{tab:inl_dataset1}。'
               '主实验模型是关内联数据上训练的 GMN，开内联重训模型是开内联数据上按同一配置训练的 GMN；每个模型用它自己训练集的 opcode 词表处理测试池。'
               '主实验模型在 coreutils 主列表上的复现：原始二进制逐条一致，Oc 有 0.1–0.3\\% 的 query 排名不同，R@1 相差不超过 0.02。')
    else:
        cap = ('GMN cross evaluation: models and test pools are crossed to separate the effect of the retrained model from that of the inlined data. Cells are R@1/MRR (\\%), common subset, pool of 1 positive + 99 negatives, same candidate lists as Tables~\\ref{tab:inl_coreutils} and \\ref{tab:inl_dataset1}. '
               'The main model is the GMN trained on the no-inline data; the inline-retrained model is trained on the inline data with the same configuration. Each model preprocesses the test pool with the opcode vocabulary of its own training set. '
               'Reproduction of the main model on the main coreutils lists: identical ranks for the original binary; for Oc, 0.1--0.3\\% of the queries rank differently and R@1 differs by at most 0.02.')
    return ('\\begin{table}[!t]\\centering\\footnotesize\n' + f'\\caption{{{cap}}}\\label{{tab:gmn_cross}}\n'
            '\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lllcccc}\n\\toprule\n'
            f'\\textbf{{{t["input"]}}} & \\textbf{{{t["model"]}}} & \\textbf{{{t["pool"]}}} & ' + ' & '.join(f'\\textbf{{{x}}}' for x in TASKS) + ' \\\\\n\\midrule\n'
            + '\n'.join(r for r in rows if r) + '\n\\bottomrule\n\\end{tabular}\\end{adjustbox}\n\\end{table}\n')


# ---------------------------------------------------------------- Ghidra
GT = ['original', 'MG', 'O0', 'O3', 'Oc', 'GMG', 'GO0', 'GO3', 'GOc']
GNAME = {'zh': {'original': '原始二进制', 'MG': 'Hex-Rays MG', 'O0': 'Hex-Rays O0', 'O3': 'Hex-Rays O3', 'Oc': 'Hex-Rays Oc',
                'GMG': 'Ghidra MG', 'GO0': 'Ghidra O0', 'GO3': 'Ghidra O3', 'GOc': 'Ghidra Oc'}}
GNAME['en'] = {k: ('original binary' if k == 'original' else v) for k, v in GNAME['zh'].items()}
GM = [('Catalog1', 'Catalog1'), ('FSS', 'FSS'), ('CLAP', 'CLAP'), ('Qwen3-Emb-0.6B', 'Qwen 0.6B')]


def ghidra_table(L, ds):
    d = json.load(open(E / 'ghidra_scores' / f'ghidra5_{ds}.json'))
    t = T[L]
    rows = []
    for i, (mk, mn) in enumerate(GM):
        if i:
            rows.append('\\midrule')
        best = {}
        for x in TASKS:
            for p in ('p100', 'p10000'):
                vals = [d[mk][g][p][x][0] for g in GT if d[mk][g][p][x] is not None]
                best[(x, p)] = max(vals)
        for k, g in enumerate(GT):
            cells = []
            for x in TASKS:
                for p in ('p100', 'p10000'):
                    v = d[mk][g][p][x]
                    s = cell(v, '—')
                    if v is not None and abs(v[0] - best[(x, p)]) < 1e-9:
                        s = f'\\textbf{{{s}}}'
                    cells.append(s)
            rows.append(f'{mn if k == 0 else ""} & {GNAME[L][g]} & ' + ' & '.join(cells) + ' \\\\')
            if g == 'Oc' and mk == 'Qwen3-Emb-0.6B':  # Qwen reads IR directly: the main-table input, not bolded
                rr = json.load(open(E / 'scores/cpu_seed42/by_label/qwen3emb06b_oc_ir_canon' / ds / 'results.json'))['tasks']
                ir = [f"{rr[x][f'pool{p[1:]}']['R1']:.1f}/{rr[x][f'pool{p[1:]}']['MRR']:.1f}" for x in TASKS for p in ('p100', 'p10000')]
                rows.append(f' & \\textit{{Hex-Rays Oc IR}} & ' + ' & '.join(f'\\textit{{{c}}}' for c in ir) + ' \\\\')
            if g == 'GOc' and mk == 'Qwen3-Emb-0.6B' and (E / 'scores/cpu_seed42/by_label/qwen3emb06b_goc_ir_canon' / ds / 'results.json').exists():
                rr = json.load(open(E / 'scores/cpu_seed42/by_label/qwen3emb06b_goc_ir_canon' / ds / 'results.json'))['tasks']
                ir = [f"{rr[x][f'pool{p[1:]}']['R1']:.1f}/{rr[x][f'pool{p[1:]}']['MRR']:.1f}" for x in TASKS for p in ('p100', 'p10000')]
                rows.append(f' & \\textit{{Ghidra Oc IR}} & ' + ' & '.join(f'\\textit{{{c}}}' for c in ir) + ' \\\\')
            if g in ('original', 'Oc'):
                rows.append('\\cmidrule(lr){2-10}')
    q = queries('cpu_seed42', ds)
    qs = ', '.join(f'{x} {q[x]:,}' for x in TASKS)
    if L == 'zh':
        cap = (f'{DS[ds]} 前端消融：把 lift 前端从 Hex-Rays 换成 Ghidra，其余流程不变。每格为 R@1/MRR（\\%），每个方法每列最高的 R@1 加粗。'
               f'测试池和候选列表与主实验相同（种子 42），query 数：{qs}；“100” 为 1 个正样本 + 99 个负样本的池，“10k” 为 1 + 9,999。'
               'MG：只做逐指令翻译（Hex-Rays 最早一层微码 MMAT\\_GENERATED；Ghidra 原始 P-Code），不经过反编译器的优化；O0：反编译器优化后的结果直接转成 LLVM IR，不再做 LLVM 优化；O3、Oc：在 O0 的 IR 上再跑 LLVM -O3 或 -Oc。'
               '所有 lift 后的输入都重编译成 .re（32 位来源编成 x86，64 位编成 x86-64），各方法读 .re（Qwen 读 .re 的规范化汇编）。四个方法都不训练。Qwen 块中斜体的 Hex-Rays Oc IR / Ghidra Oc IR 两行是 Qwen 直接读对应前端的 Oc IR 文本（与主表同一处理：函数切分、normalize、局部名重编号、同一指令），输入类型与其余各档不同，不参与加粗；Ghidra Oc IR 只算了 coreutils，lift 拒绝的函数按未命中计分。'
               'lift 拒绝的函数，以及 z3 的 mips32-gcc-4.8 O2/O3/Os 三个构建（Ghidra 分析卡死，5,083 个池函数）在 Ghidra 各档按未命中计分，规则同 MG。' + TASKDEF[L])
    else:
        cap = (f'{DS[ds]} frontend ablation: the lifting frontend is switched from Hex-Rays to Ghidra; everything else is unchanged. Cells are R@1/MRR (\\%); the best R@1 per method and column is bold. '
               f'Test pool and candidate lists are those of the main experiment (seed 42); queries: {qs}; "100" = 1 positive + 99 negatives, "10k" = 1 + 9,999. '
               'MG: instruction-by-instruction translation only (Hex-Rays earliest microcode MMAT\\_GENERATED; Ghidra raw P-Code), without the decompiler\'s optimization. O0: the decompiler-optimized result translated to LLVM IR without LLVM optimization. O3, Oc: LLVM -O3 or -Oc on the O0 IR. '
               'All lifted inputs are recompiled to .re (32-bit sources to x86, 64-bit to x86-64); methods read the .re (Qwen reads its normalized assembly). None of the four methods is trained. The italic Hex-Rays Oc IR / Ghidra Oc IR rows in the Qwen block are Qwen reading the Oc IR text of that frontend directly (prepared as for the main table: per-function split, normalization, local-name renumbering, same instruction); their input type differs from the other tiers and they are not included in the bold. Ghidra Oc IR is computed for coreutils only; functions rejected by the lifter are scored as misses. '
               'Functions rejected by the lifter, and the three z3 builds mips32-gcc-4.8 O2/O3/Os (Ghidra analysis hangs; 5,083 pool functions), are scored as misses in every Ghidra tier, as for MG. ' + TASKDEF[L])
    return ('\\begin{table*}[!t]\\centering\\footnotesize\n' + f'\\caption{{{cap}}}\\label{{tab:ghidra_{ds}}}\n'
            '\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{llcccccccc}\n\\toprule\n'
            '\\multicolumn{2}{c}{} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{x}}}}}' for x in TASKS) + ' \\\\ '
            + ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(4)) + '\n'
            + f'\\textbf{{{t["method"]}}} & \\textbf{{{t["input"]}}} & ' + ' & '.join('\\textbf{100} & \\textbf{10k}' for _ in TASKS) + ' \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\\end{adjustbox}\n\\end{table*}\n')


def ghidra_counts():
    """64-cell win counts (R@1), same comparisons as RESULTS_ghidra5_summary.md."""
    D = {ds: json.load(open(E / 'ghidra_scores' / f'ghidra5_{ds}.json')) for ds in DS}
    comps = [('GO0', 'GMG'), ('GO0', 'original'), ('GOc', 'original'), ('GMG', 'original'), ('GOc', 'GO3'), ('GOc', 'GO0'),
             ('GO0', 'O0'), ('GOc', 'Oc'), ('O0', 'MG')]
    out = []
    for a, b in comps:
        per = []
        for mk, _ in GM:
            n = w = 0
            for ds in DS:
                for x in TASKS:
                    for p in ('p100', 'p10000'):
                        va, vb = D[ds][mk][a][p][x], D[ds][mk][b][p][x]
                        n += 1
                        w += va is not None and vb is not None and va[0] > vb[0]
            per.append((w, n))
        out.append((a, b, sum(x for x, _ in per), sum(y for _, y in per), per))
    return out


def counts_table(L):
    t = T[L]
    rows = []
    for a, b, w, n, per in ghidra_counts():
        rows.append(f'{GNAME[L][a]} $>$ {GNAME[L][b]} & \\textbf{{{w}/{n}}} & ' + ' & '.join(f'{x}/{y}' for x, y in per) + ' \\\\')
    if L == 'zh':
        cap = ('前端消融的胜负统计：左边的输入在多少格里 R@1 高于右边的输入。每个方法 16 格（2 个数据集 × 4 个任务 × 2 个池），合计 64 格；数据来自表~\\ref{tab:ghidra_dataset1} 和 \\ref{tab:ghidra_coreutils}。')
        h = '比较'
    else:
        cap = ('Win counts of the frontend ablation: in how many cells the left input has a higher R@1 than the right input. 16 cells per method (2 datasets × 4 tasks × 2 pools), 64 in total; from Tables~\\ref{tab:ghidra_dataset1} and \\ref{tab:ghidra_coreutils}.')
        h = 'Comparison'
    return ('\\begin{table}[!t]\\centering\\footnotesize\n' + f'\\caption{{{cap}}}\\label{{tab:ghidra_counts}}\n'
            '\\begin{adjustbox}{max width=\\linewidth}\\begin{tabular}{lccccc}\n\\toprule\n'
            f'\\textbf{{{h}}} & \\textbf{{all}} & ' + ' & '.join(f'\\textbf{{{n}}}' for _, n in GM) + ' \\\\\n\\midrule\n'
            + '\n'.join(rows) + '\n\\bottomrule\n\\end{tabular}\\end{adjustbox}\n\\end{table}\n')


# ---------------------------------------------------------------- text
def v(ver, ds, lab, x, p, kind='emb'):
    return (emb if kind == 'emb' else sig)(ver, ds, lab, x, p)[0]


def text(L):
    r = lambda ver, ds, lab, x, kind='emb': f'{v(ver, ds, lab, x, "10000", kind):.1f}'
    rell = {ds: {x: (r('noinline', ds, 'rell_Oc', x), r('inline', ds, 'rell_Oc', x)) for x in TASKS} for ds in DS}
    g_inl = f"{sig('cross', 'coreutils', 'gmn_inline_on_main_Oc', 'XA', '100')[0]:.1f}"
    g_main = f"{sig('noinline', 'coreutils', 'gmn_Oc', 'XA', '100')[0]:.1f}"
    if L == 'zh':
        return f"""
\\begin{{abstract}}
本报告是两组补充实验。（1）\\textbf{{内联消融}}：把 Dataset-1 和 coreutils 用编译器默认的内联设置重新编译，所有需要训练的方法在开内联的数据上按主实验设置重训，再在两版的共同函数上配对比较（表~\\ref{{tab:inl_coreutils}}、\\ref{{tab:inl_dataset1}}）。开内联后所有方法都是 XO 下降最多、XA 基本不变；lift + Oc 带来的提升在 GMN 以外的方法上仍然成立。GMN 例外，交叉评测（表~\\ref{{tab:gmn_cross}}）显示原因是开内联重训的 Oc 模型偏弱，而不是数据。（2）\\textbf{{前端消融}}：把 lift 前端从 Hex-Rays 换成 Ghidra（表~\\ref{{tab:ghidra_dataset1}}、\\ref{{tab:ghidra_coreutils}}、\\ref{{tab:ghidra_counts}}）。“只做逐指令翻译没有收益，收益来自反编译器的优化”这一结论换成 Ghidra 后依然成立；Hex-Rays 的结果整体更好，-Oc 相对 O0 的优势在 Ghidra 上不稳定。
\\end{{abstract}}

\\section{{内联消融}}\\label{{sec:inline}}
\\textbf{{设置。}}主实验的两个数据集在编译时关闭了 gcc/clang 的内联和 IPA 克隆。这里去掉所有 -fno-* 选项，其余（编译器、架构、优化级别、补丁）不变，重新编译 Dataset-1 和 coreutils，用同一个冻结的 lifter 处理。测试池按主实验协议重建，并去掉 gcc 的克隆和片段（.isra、.constprop、.part、.cold）。为了配对比较，表中只用两版都有的函数（同一二进制、同名函数）。ReLL（Oc IR）、GMN、GNN-s2v、Asm2Vec、HermesSim 在开内联的训练集上按主实验设置重训。

\\textbf{{结果。}}
\\begin{{itemize}}
\\item 开内联后所有方法都是 XO 下降最多，XA 几乎不变，XC、XM 中等下降。ReLL 在 10k 池上：Dataset-1 XO 从 {rell['dataset1']['XO'][0]} 降到 {rell['dataset1']['XO'][1]}，XA 从 {rell['dataset1']['XA'][0]} 到 {rell['dataset1']['XA'][1]}；coreutils XO 从 {rell['coreutils']['XO'][0]} 降到 {rell['coreutils']['XO'][1]}。
\\item lift + Oc 相对原始输入的提升在开内联后依然存在：不训练的方法、GNN-s2v 和 Asm2Vec 在 XA、XC、XM 上的提升基本不变，XO 上的提升缩小但仍为正（Asm2Vec 的 XO 除外）。
\\item GMN 是例外：开内联后 Oc .re 不再优于原始二进制。表~\\ref{{tab:gmn_cross}} 显示，主实验模型在开内联数据上仍有明显的 Oc 提升，而开内联重训的 Oc 模型连在关内联数据上也明显偏弱（coreutils XA，100 的池：{g_inl} 对 {g_main}），所以这是这次重训的问题，不是内联数据的问题。
\\item ReLL 的位置不变：仍落后 HermesSim、领先其余方法；Dataset-1 上与 HermesSim 的差距在 XO、XM 上变大。
\\end{{itemize}}

\\section{{前端消融：Hex-Rays 对 Ghidra}}\\label{{sec:ghidra}}
\\textbf{{设置。}}用 Ghidra 的 P-Code 实现同样的 lifter（冻结版本 96db0462b7d6f5b8），产生与 Hex-Rays 对应的四档输入：MG（逐指令翻译）、O0（反编译器优化后、不做 LLVM 优化）、O3、Oc。lifter 不允许用 undef 或跳过来掩盖无法翻译的内容，无法正确翻译的函数直接拒绝。四个不训练的方法在主实验的测试池和候选列表上评测。

\\textbf{{结果。}}
\\begin{{itemize}}
\\item 主结论换成 Ghidra 后依然成立：Ghidra O0 和 Ghidra Oc 在全部 64 格都高于原始二进制，也都高于 Ghidra MG；只做逐指令翻译（MG）没有收益（表~\\ref{{tab:ghidra_counts}}）。
\\item Hex-Rays 的结果整体更好，CLAP 上差距最大；Catalog1、FSS、Qwen 两个前端互有胜负。
\\item -Oc 相对 O0 的优势在 Ghidra 上不稳定：Catalog1、FSS 上 Ghidra Oc 多数格子更好，Qwen 上全部 16 格都不如 Ghidra O0。-Oc 的 pass 序列是在 Hex-Rays 的 IR 上选出来的，它和前端有关。
\\end{{itemize}}
"""
    return f"""
\\begin{{abstract}}
This report covers two supplementary experiments. (1) \\textbf{{Inlining ablation}}: Dataset-1 and coreutils are rebuilt with the compilers' default inlining, every trained method is retrained on the inline data with the main settings, and the two builds are compared on their common functions (Tables~\\ref{{tab:inl_coreutils}} and \\ref{{tab:inl_dataset1}}). With inlining, every method drops most on XO while XA stays nearly unchanged; the gain from lifting + Oc still holds for every method except GMN. The cross evaluation (Table~\\ref{{tab:gmn_cross}}) shows that the GMN exception comes from a weak inline-retrained Oc model, not from the data. (2) \\textbf{{Frontend ablation}}: the lifting frontend is switched from Hex-Rays to Ghidra (Tables~\\ref{{tab:ghidra_dataset1}}, \\ref{{tab:ghidra_coreutils}} and \\ref{{tab:ghidra_counts}}). The finding that instruction-level translation alone does not help and the gain comes from the decompiler's optimization holds with Ghidra as well; Hex-Rays is better overall, and the advantage of -Oc over O0 is not stable with Ghidra.
\\end{{abstract}}

\\section{{Inlining ablation}}\\label{{sec:inline}}
\\textbf{{Setup.}} The main datasets were built with gcc/clang inlining and IPA clones disabled. Here all -fno-* flags are removed and everything else (compilers, architectures, optimization levels, patches) is kept; Dataset-1 and coreutils are rebuilt and processed with the same frozen lifter. The test pools follow the main protocol, and gcc clones and fragments (.isra, .constprop, .part, .cold) are excluded. For a paired comparison, the tables use only functions present in both builds (same binary and function name). ReLL (Oc IR), GMN, GNN-s2v, Asm2Vec and HermesSim are retrained on the inline training set with the main settings.

\\textbf{{Results.}}
\\begin{{itemize}}
\\item With inlining, every method drops most on XO; XA is nearly unchanged and XC and XM drop moderately. ReLL at 10k: Dataset-1 XO {rell['dataset1']['XO'][0]} to {rell['dataset1']['XO'][1]}, XA {rell['dataset1']['XA'][0]} to {rell['dataset1']['XA'][1]}; coreutils XO {rell['coreutils']['XO'][0]} to {rell['coreutils']['XO'][1]}.
\\item The gain of lifting + Oc over the original input persists: for the untrained methods, GNN-s2v and Asm2Vec, the gain on XA, XC and XM is nearly unchanged, and the gain on XO shrinks but stays positive (except Asm2Vec on XO).
\\item GMN is the exception: with inlining, Oc .re is no longer better than the original binary. Table~\\ref{{tab:gmn_cross}} shows that the main model keeps a clear Oc gain on the inline data, while the inline-retrained Oc model is weak even on the no-inline data (coreutils XA, pool 100: {g_inl} vs {g_main}). The exception therefore comes from this retraining, not from the inlined data.
\\item ReLL keeps its position: behind HermesSim and ahead of all other methods; on Dataset-1 its gap to HermesSim grows on XO and XM.
\\end{{itemize}}

\\section{{Frontend ablation: Hex-Rays vs Ghidra}}\\label{{sec:ghidra}}
\\textbf{{Setup.}} The same lifter is implemented on Ghidra P-Code (frozen version 96db0462b7d6f5b8), producing four tiers matching Hex-Rays: MG (instruction-level translation), O0 (decompiler-optimized, no LLVM optimization), O3 and Oc. The lifter never uses undef values or skips to hide untranslatable content; functions it cannot translate correctly are rejected. Four untrained methods are evaluated on the main test pools and candidate lists.

\\textbf{{Results.}}
\\begin{{itemize}}
\\item The main finding holds with Ghidra: Ghidra O0 and Ghidra Oc beat the original binary and Ghidra MG in all 64 cells; instruction-level translation alone (MG) does not help (Table~\\ref{{tab:ghidra_counts}}).
\\item Hex-Rays is better overall, most clearly for CLAP; for Catalog1, FSS and Qwen the two frontends trade wins.
\\item The advantage of -Oc over O0 is not stable with Ghidra: Ghidra Oc wins most cells for Catalog1 and FSS, but loses all 16 cells to Ghidra O0 for Qwen. The -Oc pass sequence was selected on Hex-Rays IR and depends on the frontend.
\\end{{itemize}}
"""


PRE_ZH = r"""\documentclass[conference]{IEEEtran}
\usepackage{fontspec}
\usepackage[CJKmath=true]{xeCJK}
\setmainfont{TeX Gyre Termes}
\setCJKmainfont{Noto Serif CJK SC}[BoldFont=Noto Serif CJK SC Bold]
\setCJKsansfont{Noto Sans CJK SC}
\setCJKmonofont{Noto Sans CJK SC}
\renewcommand{\figurename}{图}
\renewcommand{\tablename}{表}
\renewcommand{\abstractname}{摘要}
\linespread{1.08}
"""
PRE_EN = r"""\documentclass[conference]{IEEEtran}
\usepackage{fontspec}
\setmainfont{TeX Gyre Termes}
"""
PRE_COMMON = r"""\setmonofont{DejaVu Sans Mono}[Scale=0.82]
\usepackage{graphicx,booktabs,tabularx,adjustbox,array}
\usepackage{enumitem}
\usepackage{morefloats}
\usepackage{placeins}
\usepackage[hidelinks]{hyperref}
\setlist[itemize]{leftmargin=12pt, itemsep=1pt, topsep=2pt, parsep=0pt}
\renewcommand{\arraystretch}{1.1}
\setlength{\tabcolsep}{4pt}
\setlength{\emergencystretch}{3em}
\setcounter{totalnumber}{6}\setcounter{topnumber}{4}\setcounter{dbltopnumber}{3}
\renewcommand{\topfraction}{0.9}\renewcommand{\dbltopfraction}{0.9}\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.8}\renewcommand{\dblfloatpagefraction}{0.8}
\begin{document}
"""

OUTD.mkdir(parents=True, exist_ok=True)
for L in ('zh', 'en'):
    doc = (PRE_ZH if L == 'zh' else PRE_EN) + PRE_COMMON
    doc += f'\\title{{{T[L]["title"]}}}\n\\author{{ReLL internal experiment report, {DATE}}}\n\\maketitle\n'
    body = text(L)
    i = body.index('\\section{', body.index('\\section{') + 1)  # before the Ghidra section
    doc += body[:i]
    doc += cross_table(L) + inline_table(L, 'coreutils') + inline_table(L, 'dataset1')
    doc += '\\FloatBarrier\n' + body[i:]
    doc += counts_table(L) + ghidra_table(L, 'coreutils') + ghidra_table(L, 'dataset1')
    doc += '\\end{document}\n'
    tex = OUTD / f'REPORT_{DATE}_{L}.tex'
    tex.write_text(doc)
    for _ in range(2):
        r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', tex.name], cwd=OUTD, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:]); raise SystemExit(f'xelatex failed for {L}')
    pdf = W / 'docs' / f'REPORT_{DATE}_{L}.pdf'
    (OUTD / f'REPORT_{DATE}_{L}.pdf').replace(pdf)
    print('wrote', pdf)

# ---------------------------------------------------------------- tables only (English, for sharing): the 4 big tables, one per page
doc = PRE_EN + PRE_COMMON.replace('\\begin{document}\n', '\\pagestyle{empty}\n\\begin{document}\n')
big = [inline_table('en', 'coreutils'), inline_table('en', 'dataset1'), ghidra_table('en', 'coreutils'), ghidra_table('en', 'dataset1')]
doc += '\n\\clearpage\n'.join(b.replace('\\begin{table*}[!t]', '\\begin{table*}[p]') for b in big) + '\n\\end{document}\n'
tex = OUTD / f'TABLES_{DATE}_en.tex'
tex.write_text(doc)
for _ in range(2):
    r = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', tex.name], cwd=OUTD, capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-3000:]); raise SystemExit('xelatex failed for tables')
(OUTD / f'TABLES_{DATE}_en.pdf').replace(W / 'docs' / f'TABLES_{DATE}_en.pdf')
print('wrote', W / 'docs' / f'TABLES_{DATE}_en.pdf')
