"""Lay out an inline (or any) Dataset-1 build like the released noinline package and compare it with it.

usage: python layout_inline.py <build_out> <noinline_manifest.tsv> <dst>
  build_out              run_one_cell.sh output root: <build_out>/<project>/<cell>/<binary>
  noinline_manifest.tsv  manifest.tsv of the noinline package (split project binary_name ... sha256 ... priority)
  dst                    writes <dst>/Dataset-1/<binary_name> (hard links), <dst>/manifest.tsv, <dst>/SHA256SUMS
manifest.tsv keeps the noinline columns and priority and adds sha256 (of the new binary), noinline_sha256 and
same_as_noinline (byte-identical to the noinline binary of the same name; such binaries can reuse the noinline
downstream data). Exit code 1 if any expected binary is missing.
"""
import csv
import hashlib
import os
import sys
from pathlib import Path

out, man, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows = list(csv.DictReader(open(man), delimiter='\t'))
missing, res = [], []
for r in rows:
    split, proj, name = r['binary_name'].split('/')
    cell, binary = name.split('_', 1)
    src = out / proj / cell / binary
    if not src.is_file():
        missing.append(r['binary_name'])
        continue
    d = dst / 'Dataset-1' / r['binary_name']
    d.parent.mkdir(parents=True, exist_ok=True)
    if d.exists():
        d.unlink()
    os.link(src, d)
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    res.append(dict(r, noinline_sha256=r['sha256'], sha256=sha, bytes=src.stat().st_size,
                    same_as_noinline=int(sha == r['sha256'])))
cols = list(rows[0].keys()) + ['noinline_sha256', 'same_as_noinline']
with open(dst / 'manifest.tsv', 'w', newline='') as f:
    w = csv.DictWriter(f, cols, delimiter='\t')
    w.writeheader()
    w.writerows(res)
with open(dst / 'SHA256SUMS', 'w') as f:
    for r in sorted(res, key=lambda x: x['binary_name']):
        f.write(f"{r['sha256']}  Dataset-1/{r['binary_name']}\n")
same = {}
for r in res:
    k = r['opt']
    same.setdefault(k, [0, 0])
    same[k][0] += r['same_as_noinline']
    same[k][1] += 1
print(f'{len(res)}/{len(rows)} binaries laid out; missing {len(missing)}')
for k in sorted(same):
    print(f'  {k}: identical to noinline {same[k][0]}/{same[k][1]}')
for m in missing[:20]:
    print('  missing', m)
sys.exit(1 if missing else 0)
