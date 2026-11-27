"""S11 ablation BinDiff table: three tiers on the SAME O0 x O3 pairs (5 rev.ng archs) - original binaries
(S8 bindiff/coreutils/diff/orig), EIR .re (eir/ablation/bindiff/diff/eir), Oc .re (S8 diff/re).
Metric exactly as bindiff/scripts/aggregate_coreutils.py (paper Table 2): per pair AVG(similarity) over matched functions
with name1 = name2 and basicblocks >= 3; each (O0 arch, O3 arch) cell averages its pairs; overall = mean over cells.
Only pairs with a value in all three tiers are used. Writes eir/ablation/bindiff/table_eir.{md,json}.
"""
import json, re, sqlite3
from collections import defaultdict
from pathlib import Path

ARCHS = ['arm32', 'arm64', 'mips32', 'x86', 'x64']
DIRS = {'original': Path('/artifact/rell/workspace/exp/bindiff/coreutils/diff/orig'),
        'EIR': Path('/artifact/rell/workspace/exp/eir/ablation/bindiff/diff/eir'),
        'Oc': Path('/artifact/rell/workspace/exp/bindiff/coreutils/diff/re')}
NAME = re.compile(r'^(?P<a>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-O0_(?P<bin>.+?)(\.re|\.eir)?_vs_(?P<b>[a-z]+\d+)-(?P=comp)-(?P=ver)-O3_(?P=bin)(\.re|\.eir)?\.BinDiff$')


def scores(d):
    out = {}
    for f in d.glob('*.BinDiff'):
        m = NAME.match(f.name)
        if not m or m['a'] not in ARCHS or m['b'] not in ARCHS:
            continue
        con = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
        rows = con.execute('SELECT name1, name2, similarity FROM function WHERE basicblocks >= 3').fetchall()
        con.close()
        sims = [x for n1, n2, x in rows if n1 == n2]
        if sims:
            out[(m['a'], m['b'], m['comp'], m['ver'], m['bin'])] = sum(sims) / len(sims)
            NF[d][(m['a'], m['b'], m['comp'], m['ver'], m['bin'])] = len(sims)
    return out


NF = defaultdict(dict)  # functions entering the metric (name1 = name2, basicblocks >= 3) per pair
S = {t: scores(d) for t, d in DIRS.items()}
keys = sorted(set.intersection(*(set(v) for v in S.values())))
mean = lambda xs: sum(xs) / len(xs) if xs else None
res = {'pairs': {t: len(v) for t, v in S.items()}, 'pairs_all_three': len(keys),
       'functions_in_metric': {t: sum(NF[d][k] for k in keys) for t, d in DIRS.items()}}
cell = defaultdict(lambda: defaultdict(list))
for k in keys:
    for t in S:
        cell[(k[0], k[1])][t].append(S[t][k])
C = {c: {t: mean(v[t]) for t in S} for c, v in cell.items()}
res['cells'] = len(C)
res['all'] = {t: mean([C[c][t] for c in C]) for t in S}
# Inc as in aggregate_coreutils.py: per-cell (tier - original) / original, then the mean over cells; not split by compiler
res['inc'] = {t: mean([(C[c][t] - C[c]['original']) / C[c]['original'] for c in C]) for t in ('EIR', 'Oc')}
lines = [f"BinDiff, coreutils, O0 x O3, archs {','.join(ARCHS)}; pairs with all three tiers: {len(keys)} "
         f"(original {res['pairs']['original']}, EIR {res['pairs']['EIR']}, Oc {res['pairs']['Oc']}); cells {len(C)}", '',
         '| original | EIR .re | Oc .re | Inc EIR | Inc Oc |', '|---|---|---|---|---|',
         f"| {res['all']['original']:.3f} | {res['all']['EIR']:.3f} | {res['all']['Oc']:.3f} | "
         f"{res['inc']['EIR'] * 100:+.1f}% | {res['inc']['Oc'] * 100:+.1f}% |"]
# functions BinDiff skips as "excessively large" (stderr of the diff runs): the EIR diffs vs the S8 orig + re diffs (all archs)
W = Path('/artifact/rell/workspace/exp/eir/ablation/bindiff')
S8 = Path('/artifact/rell/workspace/exp/bindiff/coreutils')
big = lambda p: sum('excessively large' in l for l in open(p, errors='replace'))
njobs = lambda p: sum(1 for l in open(p) if l.strip())
res['too_large'] = {'EIR': {'diffs': njobs(W / 'jobs/diff.tsv'), 'skipped': big(W / 'logs/diff.stderr')},
                    'S8_orig_re': {'diffs': njobs(S8 / 'jobs/diff.tsv'), 'skipped': big(S8 / 'logs/diff.stderr')}}
lines += ['', f"skipped as excessively large: EIR {res['too_large']['EIR']['skipped']} in {res['too_large']['EIR']['diffs']} diffs; "
              f"S8 original + Oc .re {res['too_large']['S8_orig_re']['skipped']} in {res['too_large']['S8_orig_re']['diffs']} diffs (all archs)"]
(W / 'table_eir.md').write_text('\n'.join(lines) + '\n'); (W / 'table_eir.json').write_text(json.dumps(res, indent=1))
print('\n'.join(lines))
