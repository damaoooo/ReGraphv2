"""Pack the HermesSim round-2 inputs for Cluster.

Per group (dataset1_original, dataset1_Oc, coreutils_original, coreutils_Oc):
  hermes_s6_<group>_cfg_summary.tar.zst : cfg_summary/<split>/<bin>_cfg_summary.json
  binaries_<group>.tsv                  : split, idb_path, Cluster input path, sha256 (from the S2 manifests, i.e. the
                                          exact files the IDA features came from), function count
Writes SHA256SUMS over the package dir.
usage: pack.py <build out dir> <package dir>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

GROUPS = ['dataset1_original', 'dataset1_Oc', 'coreutils_original', 'coreutils_Oc']
IDX = Path('/artifact/rell/workspace/data/ida-features/manifests')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


out, pkg = Path(sys.argv[1]), Path(sys.argv[2])
pkg.mkdir(parents=True, exist_ok=True)
rep = pd.read_csv(out / 'summaries.tsv', sep='\t')
for g in GROUPS:
    idx = pd.read_csv(IDX / f'{g}_index.tsv', sep='\t')
    r = rep[rep.group == g][['split', 'idb_path', 'written']].merge(idx[['idb_path', 'path', 'sha256']], on='idb_path',
                                                                    how='left', validate='one_to_one')
    assert r.path.notna().all(), g
    r.rename(columns={'written': 'functions'}).sort_values(['split', 'idb_path']) \
        .to_csv(pkg / f'binaries_{g}.tsv', sep='\t', index=False)
    tar = pkg / f'hermes_s6_{g}_cfg_summary.tar.zst'
    splits = ' '.join(sorted(p.name for p in (out / 'cfg_summary' / g).iterdir()))
    subprocess.run(f'tar -C {out / "cfg_summary" / g} --transform "s,^,cfg_summary/," -cf - {splits} '
                   f'| zstd -q -T8 -19 -o {tar} -f', shell=True, check=True)
files = sorted(p for p in pkg.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
(pkg / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
print((pkg / 'SHA256SUMS').read_text())
