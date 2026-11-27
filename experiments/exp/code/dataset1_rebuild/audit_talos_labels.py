"""Audit the released Talos Dataset-1 binaries: does each file's real architecture and recorded compiler (ELF
.comment) match its name <arch>-<compiler>-<version>-<opt>_<binary>?
Reads /mnt/nas/Dataset-1/<project>/*. Output: audit_talos_labels.tsv (one row per binary) and a summary of mismatches.
The .comment of a statically or dynamically linked binary also lists the toolchain of crt/libc objects (e.g. "GCC:
(Ubuntu 7.x)"), so the check is: the labelled compiler+version appears among the .comment entries, and no other
compiler of the same family with a different version is the only one present."""
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path('/mnt/nas/Dataset-1')
H = Path(__file__).resolve().parent
MACH = {'x86': ('ELF 32-bit LSB', 'Intel 80386'), 'x64': ('ELF 64-bit LSB', 'x86-64'), 'arm32': ('ELF 32-bit LSB', 'ARM'),
        'arm64': ('ELF 64-bit LSB', 'aarch64'), 'mips32': ('ELF 32-bit MSB', 'MIPS'), 'mips64': ('ELF 64-bit MSB', 'MIPS')}
NAME = re.compile(r'^(?P<arch>x86|x64|arm32|arm64|mips32|mips64)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-(?P<opt>O[0-3s])_(?P<bin>.+)$')


def one(p):
    m = NAME.match(p.name)
    if not m:
        return None
    f = subprocess.run(['file', '-b', str(p)], capture_output=True, text=True).stdout.strip()
    c = subprocess.run(['readelf', '-p', '.comment', str(p)], capture_output=True, text=True).stdout
    bits, mach = MACH[m['arch']]
    arch_ok = f.startswith(bits) and mach in f and not (m['arch'] == 'mips32' and '64-bit' in f)
    clangs = sorted(set(re.findall(r'clang version (\d+\.\d+)', c)))
    gccs = sorted(set(re.findall(r'GCC: \([^)]*\) (\d+\.\d+)', c)))
    v = m['ver'] if '.' in m['ver'] else m['ver'] + '.'
    if m['comp'] == 'clang':
        comp_ok = any(x.startswith(v) for x in clangs)
    else:
        comp_ok = not clangs and any(x.startswith(v) for x in gccs)
    return dict(project=p.parent.name, binary=p.name, arch_ok=arch_ok, comp_ok=comp_ok, file=f[:80],
                clang=','.join(clangs), gcc=','.join(gccs))


rel = pd.read_parquet('/home/user/lift-cost-stats/lift_stats.parquet')
rel = rel[rel.dataset == 'Dataset-1'].binary_name.str.split('/', n=1).str[1]   # '<project>/<binary>'
files = [ROOT / b for b in sorted(rel)]
with ThreadPoolExecutor(32) as ex:
    rows = [r for r in ex.map(one, files) if r]
df = pd.DataFrame(rows)
df.to_csv(H / 'audit_talos_labels.tsv', sep='\t', index=False)
bad = df[~(df.arch_ok & df.comp_ok)]
print(f'{len(df)} binaries; wrong architecture: {(~df.arch_ok).sum()}; compiler/version not as labelled: {(~df.comp_ok).sum()}')
pd.set_option('display.width', 250)
pd.set_option('display.max_colwidth', 60)
print(bad[['project', 'binary', 'arch_ok', 'comp_ok', 'clang', 'gcc', 'file']].to_string(index=False))
