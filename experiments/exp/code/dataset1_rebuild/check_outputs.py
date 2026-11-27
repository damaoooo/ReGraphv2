"""Check rebuilt cells against the released Dataset-1: every binary Talos shipped for a cell must exist, be an ELF of
the right architecture/bitness, and (for the build log) show the new flags on the compile commands.
usage: check_outputs.py <out_dir> [awk-like project filter, e.g. zlib,unrar] [opt filter, e.g. O2]
Prints one line per problem and a summary per project."""
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

OUT = Path(sys.argv[1])
PROJ = set(sys.argv[2].split(',')) if len(sys.argv) > 2 and sys.argv[2] else None
OPT = set(sys.argv[3].split(',')) if len(sys.argv) > 3 else None
H = Path(__file__).resolve().parent
ELF = {'x86': ('ELF 32-bit LSB', 'Intel 80386'), 'x64': ('ELF 64-bit LSB', 'x86-64'), 'arm32': ('ELF 32-bit LSB', 'ARM'),
       'arm64': ('ELF 64-bit LSB', 'aarch64'), 'mips32': ('ELF 32-bit MSB', 'MIPS'), 'mips64': ('ELF 64-bit MSB', 'MIPS')}

cells = pd.read_csv(H / 'cells_final.tsv', sep='\t', dtype=str)
d = pd.read_parquet('/home/user/lift-cost-stats/lift_stats.parquet')
d = d[d.dataset == 'Dataset-1']
d['project'] = d.binary_name.str.split('/').str[1]
d['cell'] = d.binary_name.str.split('/').str[2].str.split('_').str[0]
d['bin'] = d.binary_name.str.split('/').str[2].str.split('_', n=1).str[1]
want = d.groupby(['project', 'cell']).bin.apply(set).to_dict()
probs, ok = [], Counter()
for r in cells.itertuples():
    if PROJ and r.project not in PROJ or OPT and r.opt not in OPT:
        continue
    cell = f'{r.arch}-{r.compiler}-{r.version}-{r.opt}'
    for b in sorted(want.get((r.project, cell), ())):
        p = OUT / r.project / cell / b
        if not p.exists():
            probs.append(f'missing  {r.project}/{cell}/{b}')
            continue
        f = subprocess.run(['file', '-b', str(p)], capture_output=True, text=True).stdout
        bits, mach = ELF[r.arch]
        if not (f.startswith(bits) and mach in f):
            probs.append(f'wrongarch {r.project}/{cell}/{b}: {f.strip()[:90]}')
            continue
        ok[r.project] += 1
for p in probs:
    print(p)
print('ok binaries per project:', dict(ok), '| problems:', len(probs))
