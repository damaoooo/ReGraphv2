"""S3: the coreutils test function pool shared by every method (EXPERIMENT_PLAN.md §3.3, the 10-31 `_d` rules).

Steps (each logged with the number removed):
  1  Talos flowchart of the original binaries (>= 5 basic blocks), non-ppc builds only (Talos extraction has no ppc)
  2  present in the Coreutils-<L>-fused test_final_set of all 7 levels, by (bin, fva), names must agree.
     The fused sets drop functions whose IR body is <= 3 lines (FileFilter), so this also removes the stubs
     (rule 6 of §3.3; e.g. the old c_is* 'ret i1 false' bodies) at every level.
  3  within each group (program, function_name) keep one build per distinct hashopcodes (first by bin, fva)
  4  gnulib cross-program dedup (build_shared_dedup.py rule): a name is shared when in some build two programs have
     identical code (same hashopcodes); for shared names keep only the program with the most rows (ties alphabetical)
  5  inputs on both sides, as for Dataset-1: unique original IDA name at fva; Oc .re IDA function of the same name
     (or the 'sub_X' -> '_sub_X' / '.X' -> '_X' rename), unique; Catalog1 computable for both
  6  drop singleton groups
The 48 flowchart rows named 'null' were read as NaN by pandas in collect.py; the name is restored from functions.json.
Output: pools/coreutils/{keys.parquet, pool_rows.npy, pool_report.json}
usage: pool_coreutils.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
# inline ablation copy (s3_inline): inputs, levels and output configurable; defaults = the inline run
T = Path(os.environ.get('TABLES', EXP / 'features-inline/tables'))
LV = Path(os.environ.get('LEVELS_DIR', EXP / 'features-inline/levels'))
LEVELS = os.environ.get('POOL_LEVELS', 'Oc').split(',')
OUT = Path(os.environ.get('POOL_OUT', EXP / 'pools-inline')) / 'coreutils'
OUT.mkdir(parents=True, exist_ok=True)
rep = {'steps': []}


CLONE_RE = r'\.(isra|constprop|part|cold)(\.\d+)*$|\.(isra|constprop|part|cold)\.'


def drop_clones(k, label):
    """inline rule (user, 2026-11-13): gcc IPA clones (.isra/.constprop) and split fragments (.part/.cold) are not whole
    original functions -> not in the pool. ICF aliases need no rule: features are per address and IDA gives an
    address one name, so a folded function appears once."""
    if os.environ.get('CLONE_FILTER', '1') != '1':
        return k
    m = k.function_name.str.contains(CLONE_RE, regex=True)
    rep['clones_dropped'] = {s: int(k.function_name[m].str.extract(r'\.(isra|constprop|part|cold)')[0].eq(s).sum())
                             for s in ['isra', 'constprop', 'part', 'cold']}
    before = len(k)
    k = k[~m]
    step(label, before, len(k), json.dumps(rep['clones_dropped']))
    return k


def step(name, before, after, note=''):
    rep['steps'].append({'step': name, 'before': int(before), 'after': int(after), 'removed': int(before - after), 'note': note})
    print(f'{name}: {before} -> {after} (-{before - after}) {note}', flush=True)


def re_name_candidates(name):
    yield name
    if name.startswith('sub_'):
        yield '_' + name
    if name.startswith('.'):
        yield '_' + name[1:]


fo = pd.read_parquet(T / 'functions_coreutils_original.parquet', columns=['key', 'idb_path', 'fva', 'name'])
fo['fva'] = fo.fva.str.lower()
fc = pd.read_parquet(T / 'flowchart_coreutils_original.parquet', columns=['key', 'idb_path', 'fva', 'func_name', 'bb_num', 'hashopcodes'])
fc['fva'] = fc.fva.str.lower()
nan = fc.func_name.isna()
fill = fc[nan].merge(fo, on=['key', 'fva'], how='left')
assert fill.name.notna().all()
fc.loc[nan, 'func_name'] = fill.name.to_numpy()
rep['flowchart_names_restored'] = {str(k): int(v) for k, v in fill.name.value_counts().items()}

# 1
fc['bin'] = 'coreutils/' + fc.idb_path.str.slice(len('IDBs/coreutils/'), -len('.i64'))
n = len(fc)
k = fc[~fc.bin.str.contains('/ppc')].drop(columns='key').rename(columns={'func_name': 'function_name'})
k['bb_num'] = k.bb_num.astype(int)
step('1 Talos flowchart (>=5 BB), non-ppc', n, len(k))
k = drop_clones(k, '1b drop gcc clones / fragments (inline rule)')

# 2
for L in LEVELS:
    lv = pd.read_parquet(LV / f'coreutils_{L}.parquet').rename(columns={'row': f'rell_row_{L}', 'function_name': f'name_{L}'})
    before = len(k)
    k = k.merge(lv, on=['bin', 'fva'], how='inner')
    bad = k[f'name_{L}'] != k.function_name
    rep.setdefault('ir_name_mismatch', {})[L] = int(bad.sum())
    k = k[~bad].drop(columns=f'name_{L}')
    step(f'2 in Coreutils-{L}-fused test_final_set (same name)', before, len(k))

# 3
k['program'] = k.bin.str.split('_', n=1).str[1]
k = k.sort_values(['bin', 'fva']).reset_index(drop=True)
before = len(k)
k = k.drop_duplicates(['program', 'function_name', 'hashopcodes'], keep='first').reset_index(drop=True)
step('3 per-group hashopcodes dedup', before, len(k))

# 4
k['build'] = k.bin.str.split('/').str[1].str.split('_', n=1).str[0]
multi = k.groupby('function_name').program.nunique()
cand = k[k.function_name.isin(multi[multi > 1].index)]
same = cand.groupby(['function_name', 'build', 'hashopcodes']).program.nunique()
shared = sorted(set(same[same > 1].index.get_level_values(0)))
keep_prog = (k[k.function_name.isin(shared)].groupby(['function_name', 'program']).size().reset_index(name='n')
             .sort_values(['function_name', 'n', 'program'], ascending=[True, False, True])
             .drop_duplicates('function_name').set_index('function_name').program)
drop = k.function_name.isin(shared) & (k.program != k.function_name.map(keep_prog))
before = len(k)
k = k[~drop].reset_index(drop=True)
rep['gnulib_shared_names'] = len(shared)
step('4 gnulib cross-program dedup', before, len(k), f'{len(shared)} shared names')

# 5
dup_o = fo.duplicated(['idb_path', 'name'], keep=False)
before = len(k)
k = k.merge(fo[~dup_o][['idb_path', 'fva', 'name']], on=['idb_path', 'fva'], how='inner')
k = k[k.name == k.function_name].drop(columns='name')
step('5a original: IDA function at fva with the same, unique name', before, len(k))
fr = pd.read_parquet(T / 'functions_coreutils_Oc.parquet', columns=['idb_path', 'fva', 'name'])
fr['fva'] = fr.fva.str.lower()
fr = fr[~fr.duplicated(['idb_path', 'name'], keep=False)]
rnames = dict(zip(zip(fr.idb_path, fr.name), fr.fva))
res = []
for ip, nm in zip(k.idb_path, k.function_name):
    hit = (None, None, -1)
    for i, c in enumerate(re_name_candidates(nm)):
        if (ip, c) in rnames:
            hit = (rnames[(ip, c)], c, i)
            break
    res.append(hit)
k['re_fva'], k['re_name'], k['re_rule'] = zip(*res)
rep['rename_rules_used'] = {str(r): int(c) for r, c in k.re_rule.value_counts().items()}
before = len(k)
k = k[k.re_fva.notna()].copy()
step('5b Oc .re: unique IDA function with the same name (or .re rename)', before, len(k), json.dumps(rep['rename_rules_used']))
co = pd.read_parquet(T / 'catalog1_coreutils_original.parquet', columns=['idb_path', 'fva', 'catalog1_ok'])
cr = pd.read_parquet(T / 'catalog1_coreutils_Oc.parquet', columns=['idb_path', 'fva', 'catalog1_ok'])
co['fva'] = co.fva.str.lower(); cr['fva'] = cr.fva.str.lower()
before = len(k)
k = k.merge(co.rename(columns={'catalog1_ok': 'cat_o'}), on=['idb_path', 'fva'], how='left')
k = k.merge(cr.rename(columns={'fva': 're_fva', 'catalog1_ok': 'cat_r'}), on=['idb_path', 're_fva'], how='left')
rep['catalog1_fail_original'] = int((k.cat_o != True).sum()); rep['catalog1_fail_Oc'] = int((k.cat_r != True).sum())  # noqa: E712
k = k[(k.cat_o == True) & (k.cat_r == True)].drop(columns=['cat_o', 'cat_r'])  # noqa: E712
step('5c Catalog1 computable on both sides', before, len(k))

# 6
b = k.bin.str.extract(r'^coreutils/(?P<arch>[a-z]+\d+)-(?P<compiler>gcc|clang)-(?P<version>\d+)-(?P<opt>O[0-3])_(?P<prog>.+)$')
assert b.notna().all().all() and (b.prog.to_numpy() == k.program.to_numpy()).all()
k = pd.concat([k.reset_index(drop=True), b.drop(columns='prog').reset_index(drop=True)], axis=1)
g = k.groupby(['program', 'function_name']).bin.transform('size')
before = len(k)
k = k[g >= 2]
step('6 drop singleton groups', before, len(k))

k = k.sort_values(['bin', 'fva']).reset_index(drop=True)
k.insert(0, 'row', np.arange(len(k)))
k['bits'] = k.arch.map({'arm32': 32, 'arm64': 64, 'mips32': 32, 'mips64': 64, 'x86': 32, 'x64': 64})
cols = ['row', 'bin', 'program', 'function_name', 'arch', 'bits', 'compiler', 'version', 'opt',
        'idb_path', 'fva', 're_fva', 're_name', 'bb_num', 'hashopcodes'] + [f'rell_row_{L}' for L in LEVELS]
k = k[cols]
k.to_parquet(OUT / 'keys.parquet', index=False)
np.save(OUT / 'pool_rows.npy', np.arange(len(k), dtype=np.uint32))
rep.update({'pool_rows': len(k), 'groups': int(k.groupby(['program', 'function_name']).ngroups),
            'per_arch': k.arch.value_counts().to_dict(), 'per_compiler': k.compiler.value_counts().to_dict(),
            'per_opt': k.opt.value_counts().to_dict()})
(OUT / 'pool_report.json').write_text(json.dumps(rep, indent=1))
print(json.dumps({x: rep[x] for x in ['pool_rows', 'groups', 'per_arch', 'per_compiler', 'ir_name_mismatch']}))
