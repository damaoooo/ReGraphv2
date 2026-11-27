"""S11 results summary (markdown) from the score files, BinDiff table, truncation shares and Cluster's EIR IR distances.
Writes eir/ablation/RESULTS_S11.md. Framing (user, 11-05): original -> EIR .re = lifting only; EIR .re -> Oc .re =
optimization (Hex-Rays microcode optimization + the 14 Oc passes, not separated)."""
import json
from pathlib import Path

E = Path('/artifact/rell/workspace/exp')
A = E / 'eir/ablation'
SC = E / 'scores/cpu_seed42_eir/coreutils'
TASKS = ('XA', 'XO', 'XC', 'XM')
METHODS = [('Catalog1', 'catalog1'), ('FSS', 'fss'), ('CLAP', 'clap'), ('DEJINA', 'dejina'),
           ('Qwen3-Emb 0.6B (asm)', 'qwen06b_asm'), ('Qwen3-Emb 4B (asm)', 'qwen4b_asm')]


# EIR inputs with rev.ng's address:Code_<isa> tags replaced by PC (user, 11-05); tagged scores superseded (SUPERSEDED.md)
NOISA = {'clap_EIR', 'dejina_EIR', 'rell_O0_EIR', 'rell_Oc_EIR'}


def r1(label, task, pool, tagged=False):
    d = SC / (label + '_noisa' if label in NOISA and not tagged else label)
    if (d / 'results.json').exists():
        return json.loads((d / 'results.json').read_text())['tasks'][task][f'pool{pool}']['R1']
    return 100 * json.loads((d / f'{task}_p{pool}' / 'complete.json').read_text())['Recall_at_1']


rep = json.loads((E / 'pools/coreutils/pool_report.json').read_text())['r2_eir']
bd = json.loads((A / 'bindiff/table_eir.json').read_text())
tr = json.loads((A / 'trunc_share.json').read_text())
ird = json.loads(Path('/artifact/rell/workspace/data/eir/stats-irsim-eir/table_eir.json').read_text())['normkd_edit']
out = ['# S11 EIR results (coreutils, no mips64)', '',
       f"Ablation pool `cpu_seed42_eir`: {rep['pool_rows']:,} functions, {rep['groups']:,} groups. Main results and `cpu_seed42` unchanged.", '',
       '| step | removed | left |', '|---|---|---|']
out += [f"| {s['step']} | {s['removed']:,} | {s['after']:,} |" for s in rep['steps']]
out += ['', 'EIR tier: CLAP / DEJINA / ReLL inputs with rev.ng\'s "0x<addr>:Code_<isa>" tags replaced by PC (strip_isa.json, Cluster noisa fused); '
        'Qwen EIR inputs never contained them. Tagged EIR scores kept as superseded (scores/cpu_seed42_eir/SUPERSEDED.md).']
out += ['', '## A. Ablation: original binary → EIR .re (lifting only) → Oc .re (lifting + optimization)', '',
        'R@1 (%), pool 100 | pool 10,000', '', '| method | input | ' + ' | '.join(f'{t} p100' for t in TASKS) + ' | ' +
        ' | '.join(f'{t} p10k' for t in TASKS) + ' |', '|---|---|' + '---|' * 8]
for n, p in METHODS:
    for tv in ('original', 'EIR', 'Oc'):
        out.append(f'| {n} | {tv} | ' + ' | '.join(f'{r1(f"{p}_{tv}", t, pool):.1f}' for pool in (100, 10000) for t in TASKS) + ' |')
tl = bd['too_large']
out += ['', f"BinDiff (O0 x O3, 5 archs, {bd['pairs_all_three']:,} pairs, {bd['cells']} cells, gcc + clang together): original "
        f"{bd['all']['original']:.3f}, EIR .re {bd['all']['EIR']:.3f} ({bd['inc']['EIR'] * 100:+.1f}%), Oc .re {bd['all']['Oc']:.3f} "
        f"({bd['inc']['Oc'] * 100:+.1f}%).", '',
        f"BinDiff skipped functions as excessively large: EIR {tl['EIR']['skipped']:,} times in {tl['EIR']['diffs']:,} diffs; original + Oc .re "
        f"(S8, all archs) {tl['S8_orig_re']['skipped']:,} in {tl['S8_orig_re']['diffs']:,} diffs.", '',
        '## B. Qwen3-Embedding 0.6B on IR text (separate RQ)', '',
        '| input | ' + ' | '.join(f'{t} p100' for t in TASKS) + ' | ' + ' | '.join(f'{t} p10k' for t in TASKS) + ' | truncated |',
        '|---|' + '---|' * 9]
for n, lab, k in (('normalized asm (original)', 'qwen06b_asm_original', 'asm original'), ('EIR text', 'qwen06b_ir_EIR', 'IR EIR text'),
                  ('O0 IR (Hex-Rays already optimizes)', 'qwen06b_ir_O0', 'IR O0'), ('Oc IR', 'qwen06b_ir_Oc', 'IR Oc')):
    out.append(f'| {n} | ' + ' | '.join(f'{r1(lab, t, pool):.1f}' for pool in (100, 10000) for t in TASKS) + f" | {tr[k]['share'] * 100:.1f}% |")
out += ['', 'Truncation (>= 2048 tokens incl. instruction) on the ablation rows:', '', '| input | truncated | share |', '|---|---|---|']
out += [f"| {k} | {v['truncated']:,} | {v['share'] * 100:.1f}% |" for k, v in tr.items()]
out += ['', 'IR edit distance (normkd, mean ± std; Cluster stats-irsim-eir, same pairs for all rows):', '',
        '| level | XA | XO | XC | XM | NEG |', '|---|---|---|---|---|---|']
for k, n in (('O0', 'O0 (no LLVM re-optimization)'), ('Oc', 'Oc'), ('EIRmain', 'EIR text'), ('EIR', 'EIR text_b (reference)')):
    out.append(f'| {n} | ' + ' | '.join(f"{ird[k][c]['mean']:.3f} ± {ird[k][c]['std']:.3f}" for c in ('XA_v2', 'XO_v1', 'XC_v2', 'XM_v1', 'NEG_v1')) + ' |')
trr = json.loads((A / 'trunc_share_rell.json').read_text())
out += ['', 'ReLL, trained O0 / Oc models, test only (EIR = body-first fused set, eir/Coreutils-EIR-bodyfirst-fused):', '',
        '| model | input | ' + ' | '.join(f'{t} p100' for t in TASKS) + ' | ' + ' | '.join(f'{t} p10k' for t in TASKS) + ' | over 2048 (ReLL BPE) |',
        '|---|---|' + '---|' * 9]
for m, n, lab, k in (('O0', 'O0 IR', 'rell_O0_O0', 'O0'), ('O0', 'EIR body first', 'rell_O0_EIR', 'EIR bodyfirst noisa'),
                     ('Oc', 'Oc IR', 'rell_Oc_Oc', 'Oc'), ('Oc', 'EIR body first', 'rell_Oc_EIR', 'EIR bodyfirst noisa')):
    out.append(f'| {m} | {n} | ' + ' | '.join(f'{r1(lab, t, pool):.1f}' for pool in (100, 10000) for t in TASKS) + f" | {trr[k]['share'] * 100:.1f}% |")
out += ['', 'Tagged vs de-tagged EIR (R@1 pool 100 | pool 10,000; tagged = superseded):', '', '| label | ' + ' | '.join(TASKS) + ' |', '|---|' + '---|' * 4]
for lab in sorted(NOISA):
    for tg in (True, False):
        out.append(f"| {lab}{' (tagged, superseded)' if tg else ' (PC)'} | " + ' | '.join(f'{r1(lab, t, 100, tg):.1f} / {r1(lab, t, 10000, tg):.1f}' for t in TASKS) + ' |')
(A / 'RESULTS_S11.md').write_text('\n'.join(out) + '\n')
print('\n'.join(out))
