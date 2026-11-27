"""Match the Talos script cells (cells_talos.tsv, from make_cells.sh) to the builds that exist in the released Dataset-1
(5,489 binaries, lift_stats.parquet), and write the cell list for the rebuild.

A cell is (project, arch, compiler, version, opt). Output: cells.tsv (project script function version opt arch compiler
in_dataset1) for every cell that exists in Dataset-1, and a report of script cells not in Dataset-1 and of Dataset-1
builds no script produces."""
import re
import sys
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
c = pd.read_csv(H / 'cells_talos.tsv', sep='\t', names=['project', 'script', 'function', 'version', 'opt'], dtype=str)
m = c.function.str.extract(r'^do_(?P<compiler>gcc|clang)_(?P<a>x86|x64|arm|mips)(?:_(?:48|9))?(?:_(?P<bits>32|64))?$')
c['compiler'] = m.compiler
c['arch'] = m.a.where(m.a.isin(['x86', 'x64']), m.a + m.bits.fillna(''))
c['opt'] = 'O' + c.opt
bad = c[c.compiler.isna() | ~c.arch.isin(['x86', 'x64', 'arm32', 'arm64', 'mips32', 'mips64'])]
if len(bad):
    print('unparsed functions:', sorted(set(bad.function)))

d = pd.read_parquet('/home/user/lift-cost-stats/lift_stats.parquet')
d = d[d.dataset == 'Dataset-1']
d['project'] = d.binary_name.str.split('/').str[1]
b = d.drop_duplicates(['project', 'arch', 'compiler', 'version', 'opt'])[['project', 'arch', 'compiler', 'version', 'opt']]
key = ['project', 'arch', 'compiler', 'version', 'opt']
c = c.drop_duplicates(key + ['script'])
j = c.merge(b.assign(in_dataset1=True), on=key, how='left')
j['in_dataset1'] = j.in_dataset1.eq(True)
missing = b.merge(c[key].drop_duplicates(), on=key, how='left', indicator=True)
missing = missing[missing._merge == 'left_only']
print(f'Dataset-1 builds: {len(b)}; script cells: {len(c)} ({c[key].drop_duplicates().shape[0]} distinct)')
print(f'script cells in Dataset-1: {j.in_dataset1.sum()}; not in Dataset-1: {(~j.in_dataset1).sum()}')
print('not in Dataset-1, by project/function:')
print(j[~j.in_dataset1].groupby(['project', 'function', 'version']).size().to_string())
print(f'Dataset-1 builds no script produces: {len(missing)}')
print(missing.groupby(['project', 'compiler', 'version', 'arch']).size().to_string() if len(missing) else '')
dup = j[j.in_dataset1].duplicated(key, keep=False)
if dup.any():
    print('cells produced by more than one script:')
    print(j[j.in_dataset1 & dup].sort_values(key).to_string())
j[j.in_dataset1][['project', 'script', 'function', 'version', 'opt', 'arch', 'compiler']].to_csv(H / 'cells.tsv', sep='\t', index=False)
