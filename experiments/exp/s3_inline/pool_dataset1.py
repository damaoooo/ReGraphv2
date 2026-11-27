"""S3: the Dataset-1 test function pool shared by every method (EXPERIMENT_PLAN.md §3.3).

Steps (each logged with the number removed):
  1  Talos testing selection of the original binaries (rell/protocol.py, seed 11; talos/original/protocol)
  2  present in the test_final_set of all 7 ReLL levels, by (bin, function_name)
  3  every method's input exists on both sides and maps one-to-one:
       original: (idb_path, fva) in functions.json, name unique in the binary
       Oc .re:   same idb_path, IDA function with the same name (or the documented .re rename), unique
       Catalog1 computable (non-empty integer hash list) for both
     acfg_disasm / acfg_features / fss / HermesSim cfg_summary need no check: S2 ran --all-functions and rell.ida only
     completes when each of those files covers every IDA function.
  4  drop singleton groups (project, library, function_name)
Output: pools/dataset1/{keys.parquet, pool_rows.npy, pool_report.json}
usage: pool_dataset1.py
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
OUT = Path(os.environ.get('POOL_OUT', EXP / 'pools-inline')) / 'dataset1'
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
    """Names an original IDA function name may have in the Oc .re, tried in order (rename_probe.py):
    0 exact; 1 IDA dummy name 'sub_X' -> '_sub_X' (the .re symbol gets a '_' so IDA does not treat it as a dummy name);
    2 '.X' -> '_X' (symbols starting with '.', renamed for the .re). Other near-misses (e.g. nmap 'trie_insert' vs
    '_trie_insert', both names exist) are ambiguous and are not mapped."""
    yield name
    if name.startswith('sub_'):
        yield '_' + name
    if name.startswith('.'):
        yield '_' + name[1:]


# 1 Talos testing selection
sel = pd.read_csv(Path(os.environ.get('TALOS_TEST', EXP / 'talos-inline/original/protocol/testing_Dataset-1.csv')), index_col=0, dtype=str)
sel['bin'] = sel.idb_path.str.slice(len('IDBs/Dataset-1/'), -len('.i64'))
sel['fva'] = sel.fva.str.lower()
n0 = len(sel)
rep['talos_testing_selection'] = n0

# 2 all 7 levels
k = sel[['idb_path', 'bin', 'fva', 'func_name', 'bb_num', 'hashopcodes']].rename(columns={'func_name': 'function_name'})
k = drop_clones(k, '1b drop gcc clones / fragments (inline rule)')
for L in LEVELS:
    lv = pd.read_parquet(LV / f'dataset1_{L}.parquet')[['row', 'bin', 'function_name']].rename(columns={'row': f'rell_row_{L}'})
    before = len(k)
    k = k.merge(lv, on=['bin', 'function_name'], how='inner')
    step(f'2 in ReLL {L} test_final_set', before, len(k))

# 3 inputs on both sides
fo = pd.read_parquet(T / 'functions_dataset1_original.parquet', columns=['idb_path', 'fva', 'name'])
fo['fva'] = fo.fva.str.lower()
dup_o = fo.duplicated(['idb_path', 'name'], keep=False)
before = len(k)
k = k.merge(fo[~dup_o], on=['idb_path', 'fva'], how='inner')
k = k[k.name == k.function_name].drop(columns='name')
step('3a original: IDA function at fva with the same, unique name', before, len(k))

fr = pd.read_parquet(T / 'functions_dataset1_Oc.parquet', columns=['idb_path', 'fva', 'name'])
fr['fva'] = fr.fva.str.lower()
fr = fr[~fr.duplicated(['idb_path', 'name'], keep=False)]
rnames = dict(zip(zip(fr.idb_path, fr.name), fr.fva))
re_fva, re_name, rule = [], [], []
for ip, nm in zip(k.idb_path, k.function_name):
    hit = None
    for i, cand in enumerate(re_name_candidates(nm)):
        if (ip, cand) in rnames:
            hit = (rnames[(ip, cand)], cand, i)
            break
    re_fva.append(hit[0] if hit else None); re_name.append(hit[1] if hit else None); rule.append(hit[2] if hit else -1)
k['re_fva'], k['re_name'], k['re_rule'] = re_fva, re_name, rule
before = len(k)
rep['rename_rules_used'] = {str(r): int(c) for r, c in pd.Series(rule).value_counts().items()}
k = k[k.re_fva.notna()].copy()
step('3b Oc .re: unique IDA function with the same name (or .re rename)', before, len(k), json.dumps(rep['rename_rules_used']))

co = pd.read_parquet(T / 'catalog1_dataset1_original.parquet', columns=['idb_path', 'fva', 'catalog1_ok'])
cr = pd.read_parquet(T / 'catalog1_dataset1_Oc.parquet', columns=['idb_path', 'fva', 'catalog1_ok'])
co['fva'] = co.fva.str.lower(); cr['fva'] = cr.fva.str.lower()
before = len(k)
k = k.merge(co.rename(columns={'catalog1_ok': 'cat_o'}), on=['idb_path', 'fva'], how='left')
k = k.merge(cr.rename(columns={'fva': 're_fva', 'catalog1_ok': 'cat_r'}), on=['idb_path', 're_fva'], how='left')
rep['catalog1_fail_original'] = int((k.cat_o != True).sum()); rep['catalog1_fail_Oc'] = int((k.cat_r != True).sum())  # noqa: E712
k = k[(k.cat_o == True) & (k.cat_r == True)].drop(columns=['cat_o', 'cat_r'])  # noqa: E712
step('3c Catalog1 computable on both sides', before, len(k))

# labels and groups
b = k.bin.str.extract(r'^(?P<project>[^/]+)/(?P<arch>[a-z]+\d+)-(?P<compiler>gcc|clang)-(?P<version>[\d.]+)-(?P<opt>O[0-3sz])_(?P<library>.+)$')
assert b.notna().all().all()
k = pd.concat([k.reset_index(drop=True), b.reset_index(drop=True)], axis=1)
g = k.groupby(['project', 'library', 'function_name']).bin.transform('size')
before = len(k)
k = k[g >= 2]
step('4 drop singleton groups', before, len(k))

k = k.sort_values(['bin', 'fva']).reset_index(drop=True)
k.insert(0, 'row', np.arange(len(k)))
cols = ['row', 'bin', 'project', 'library', 'function_name', 'arch', 'compiler', 'version', 'opt',
        'idb_path', 'fva', 're_fva', 're_name', 'bb_num', 'hashopcodes'] + [f'rell_row_{L}' for L in LEVELS]
k = k[cols]
k['bits'] = k.arch.str.extract(r'(\d+)$')[0].astype(int).map(lambda x: 32 if x in (32, 86) else 64)
k.to_parquet(OUT / 'keys.parquet', index=False)
np.save(OUT / 'pool_rows.npy', np.arange(len(k), dtype=np.uint32))
rep.update({'pool_rows': len(k), 'groups': int(k.groupby(['project', 'library', 'function_name']).ngroups),
            'per_project': k.project.value_counts().to_dict(), 'per_arch': k.arch.value_counts().to_dict(),
            'per_compiler': k.compiler.value_counts().to_dict(), 'per_opt': k.opt.value_counts().to_dict()})
(OUT / 'pool_report.json').write_text(json.dumps(rep, indent=1))
print(json.dumps({x: rep[x] for x in ['pool_rows', 'groups', 'per_project', 'per_compiler']}))
