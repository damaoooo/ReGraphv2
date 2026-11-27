"""Package the rebuilt Dataset-1 (Dataset-1-R2) for Cluster.

Layout = the Talos release layout: <split>/<project>/<arch>-<compiler>-<version>-<opt>_<binary> (same names as the
5,489 released binaries, minus the 5 mislabeled unrar arm64-clang-3.5).
Writes ~/Dataset-1-rebuild/upload/:
  Dataset-1-R2/...                    the binaries (hard links into the build tree, no copy)
  manifest.tsv                        split project binary_name arch compiler version opt bytes sha256 old_lift_s priority
  SHA256SUMS                          sha256 of every binary, relative paths
  Dataset-1-R2-binaries.tar           tar of Dataset-1-R2/ + manifest.tsv + SHA256SUMS (what gets transferred)
priority: rank by the old Dataset-1 lift time of the same name (lift_stats.parquet, t_lift_s), slowest first; the
lift with the new lifter is ~2-3.5x slower, so the slowest builds must start first.
"""
import hashlib
import os
import re
import subprocess
from pathlib import Path

import pandas as pd

H = Path.home() / 'Dataset-1-rebuild'
B = H / 'builds/noinline_noclone'
U = H / 'upload'
SPLIT = {'openssl': 'train', 'clamav': 'train', 'curl': 'train', 'unrar': 'train', 'zlib': 'validation',
         'z3': 'test', 'nmap': 'test'}
d = pd.read_parquet('/home/user/lift-cost-stats/lift_stats.parquet')
d = d[d.dataset == 'Dataset-1']
rows = []
for r in d.itertuples():
    split, proj, name = r.binary_name.split('/')
    cell, binary = name.split('_', 1)
    src = B / proj / cell / binary
    if not src.exists():
        assert proj == 'unrar' and cell.startswith('arm64-clang-3.5'), name   # the 5 dropped cells only
        continue
    m = re.match(r'^(?P<arch>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-(?P<opt>O[0-3s])$', cell)
    dst = U / 'Dataset-1-R2' / split / proj / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    rows.append(dict(split=split, project=proj, binary_name=f'{split}/{proj}/{name}', arch=m['arch'], compiler=m['comp'],
                     version=m['ver'], opt=m['opt'], bytes=src.stat().st_size, sha256=sha,
                     old_lift_s=float(r.t_lift_s) if pd.notna(r.t_lift_s) else float('nan')))
m = pd.DataFrame(rows).sort_values('old_lift_s', ascending=False, na_position='first')
m['priority'] = range(1, len(m) + 1)
m.to_csv(U / 'manifest.tsv', sep='\t', index=False)
with open(U / 'SHA256SUMS', 'w') as f:
    for r in m.sort_values('binary_name').itertuples():
        f.write(f'{r.sha256}  Dataset-1-R2/{r.binary_name}\n')
subprocess.run(['tar', '-cf', str(U / 'Dataset-1-R2-binaries.tar'), '-C', str(U), 'Dataset-1-R2', 'manifest.tsv',
                'SHA256SUMS'], check=True)
tsha = hashlib.sha256((U / 'Dataset-1-R2-binaries.tar').read_bytes()).hexdigest()
(U / 'Dataset-1-R2-binaries.tar.sha256').write_text(f'{tsha}  Dataset-1-R2-binaries.tar\n')
print(len(m), 'binaries;', f'{m.bytes.sum() / 1e9:.2f} GB;', 'tar sha256', tsha)
print(m.head(8)[['binary_name', 'old_lift_s']].to_string(index=False))
