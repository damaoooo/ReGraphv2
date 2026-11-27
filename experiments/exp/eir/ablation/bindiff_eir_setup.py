"""S11 ablation BinDiff, tier EIR .re: unpack eir-re BinExports (sha256-checked) and write the O0 x O3 job list.
Pairing exactly as bindiff/scripts/setup.py (S8): for every (program, compiler, version), each O0 arch vs each O3 arch,
restricted to the 5 rev.ng archs (arm32, arm64, mips32, x86, x64). Original / Oc .re diffs are reused from S8
(bindiff/coreutils/diff/{orig,re}); only diff/eir is new.
Output: eir/ablation/bindiff/{export/eir/<build>_<lib>.eir.BinExport, jobs/diff.tsv}
"""
import hashlib, re, subprocess, tarfile
from collections import defaultdict
from pathlib import Path

SRC = Path('/artifact/rell/workspace/data/eir-re/binexport/coreutils_EIR/binexport')
W = Path('/artifact/rell/workspace/exp/eir/ablation/bindiff')
NAME = re.compile(r'^coreutils__EIR__coreutils__(?P<build>[a-z]+\d+-(?:gcc|clang)-[\d.]+-O[03])_(?P<lib>.+)\.BinExport$')
PAT = re.compile(r'^(?P<arch>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-(?P<opt>O[03])$')
out = W / 'export/eir'; out.mkdir(parents=True, exist_ok=True)
groups, n = defaultdict(lambda: defaultdict(list)), 0
for tar in sorted(SRC.glob('*.tar.zst')):
    want = {}
    for l in tar.with_suffix('').with_suffix('.sha256').read_text().splitlines():
        if l.strip():
            h, f = l.split(None, 1)
            want[f.strip().split('/')[-1]] = h
    proc = subprocess.Popen(['zstd', '-dcq', str(tar)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode='r|') as t:
        for m in t:
            if not m.isfile():
                continue
            base = Path(m.name).name
            g = NAME.match(base); assert g, base
            data = t.extractfile(m).read()
            assert hashlib.sha256(data).hexdigest() == want[base], base
            d = g.groupdict()
            (out / f"{d['build']}_{d['lib']}.eir.BinExport").write_bytes(data); n += 1
            b = PAT.match(d['build']).groupdict()
            groups[(d['lib'], b['comp'], b['ver'])][b['opt']].append(f"{d['build']}_{d['lib']}")
(W / 'jobs').mkdir(exist_ok=True)
jobs = [(out / f'{a}.eir.BinExport', out / f'{b}.eir.BinExport') for o in groups.values() for a in o['O0'] for b in o['O3']]
with open(W / 'jobs/diff.tsv', 'w') as fo:
    for a, b in jobs:
        fo.write(f'{a}\t{b}\t{W / "diff/eir"}\n')
print(n, 'EIR exports,', len(jobs), 'diffs,', len(groups), 'groups')
