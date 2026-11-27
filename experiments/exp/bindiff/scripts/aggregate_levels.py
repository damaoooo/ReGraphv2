# 2026-11-10: BinDiff average similarity per input level, exactly as aggregate_coreutils.py / aggregate_dataset1.py (per pair: mean
# similarity over matched functions with name1 = name2 and basicblocks >= 3; per (O0 arch, O3 arch) cell: mean over pairs; overall:
# mean over cells), on the pairs present in every requested level. usage: aggregate_levels.py <ds> <kind...>  (kinds: orig re reO0 reO3)
import re, sqlite3, sys
from collections import defaultdict
from pathlib import Path
ds, kinds = sys.argv[1], sys.argv[2:]
W = Path('/artifact/rell/workspace/exp/bindiff') / ds
NAME = re.compile(r"^(?P<a>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-O0_(?P<bin>.+?)(\.re(?:O0|O3)?)?_vs_(?P<b>[a-z]+\d+)-(?P=comp)-(?P=ver)-O3_(?P=bin)(\.re(?:O0|O3)?)?\.BinDiff$")
ARCHS = ['arm32', 'arm64', 'mips32', 'mips64', 'x86', 'x64']
def scores(kind):
    out = {}
    for f in (W / 'diff' / kind).glob('*.BinDiff'):
        m = NAME.match(f.name)
        if not m or m['a'] not in ARCHS or m['b'] not in ARCHS: continue
        con = sqlite3.connect(f'file:{f}?mode=ro', uri=True)
        sims = [x for n1, n2, x in con.execute('SELECT name1, name2, similarity FROM function WHERE basicblocks >= 3') if n1 == n2]
        con.close()
        if sims: out[(m['a'], m['b'], m['comp'], m['ver'], m['bin'])] = sum(sims) / len(sims)
    return out
S = {k: scores(k) for k in kinds}
keys = sorted(set.intersection(*[set(v) for v in S.values()]))
mean = lambda xs: sum(xs) / len(xs)
print(ds, 'pairs per level', {k: len(v) for k, v in S.items()}, 'common', len(keys))
for k in kinds:
    cell = defaultdict(list)
    for x in keys: cell[x[:2]].append(S[k][x])
    print(f'{k}: {mean([mean(v) for v in cell.values()]):.3f}  ({len(cell)} cells)')
