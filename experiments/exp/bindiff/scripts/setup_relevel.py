# 2026-11-10: BinExports of the O0 .re / O3 .re groups (Cluster, data/binexport-<V>/<ds>_<V>/) -> <ds>/export/re<V>/<build>_<lib>.re<V>.BinExport,
# and <ds>/jobs/diff_re<V>.tsv with exactly the pairs of the orig jobs (O0 of each arch vs O3 of each arch). Every member is sha256-checked.
# usage: setup_relevel.py <dataset1|coreutils> <O0|O3>
import hashlib, re, subprocess, sys, tarfile
from pathlib import Path
ds, V = sys.argv[1], sys.argv[2]
SRC = Path(f'/artifact/rell/workspace/data/binexport-{V}/{ds}_{V}/binexport')
W = Path('/artifact/rell/workspace/exp/bindiff') / ds
NAME = re.compile(rf'^(?P<ds>[a-z0-9]+)__{V}__(?P<proj>.+?)__(?P<build>[a-z]+\d+-(?:gcc|clang)-[\d.]+-O[03])_(?P<lib>.+)\.BinExport$')
out = W / 'export' / f're{V}'; out.mkdir(parents=True, exist_ok=True); n = 0
for tar in sorted(SRC.glob('*.tar.zst')):
    want = {}
    for l in tar.with_suffix('').with_suffix('.sha256').read_text().split('\n'):
        if l.strip(): h, f = l.split(None, 1); want[f.strip().split('/')[-1]] = h
    proc = subprocess.Popen(['zstd', '-dcq', str(tar)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode='r|') as t:
        for m in t:
            if not m.isfile(): continue
            base = Path(m.name).name; g = NAME.match(base); assert g, base
            data = t.extractfile(m).read(); assert hashlib.sha256(data).hexdigest() == want[base], base
            (out / f"{g['build']}_{g['lib']}.re{V}.BinExport").write_bytes(data); n += 1
    assert proc.wait() == 0, tar
jobs = []
for l in (W / 'jobs/diff.tsv').read_text().split('\n'):
    if '/export/orig/' not in l: continue
    p, s, o = l.split('\t')
    f = lambda x: str(out / (Path(x).name[:-len('.BinExport')] + f'.re{V}.BinExport'))
    jobs.append(f'{f(p)}\t{f(s)}\t{W}/diff/re{V}')
(W / f'jobs/diff_re{V}.tsv').write_text('\n'.join(jobs) + '\n')
print(ds, V, n, 'exports,', len(jobs), 'diffs')
