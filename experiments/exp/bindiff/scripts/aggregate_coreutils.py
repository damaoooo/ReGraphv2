# Table 2 for Coreutils 9.5 / Oc, computed exactly like LinkerLocalityTest/6_diff_result.py: per BinDiff pair
# AVG(similarity) over matched functions with name1 = name2 AND basicblocks >= MIN_BB (paper: 3); each cell
# (O0 arch row, O3 arch column) averages its pairs with equal weight; Inc = (after - before) / before per cell; AVG
# row/column and the overall Inc are means over cells. Only pairs present (non-null) in both orig and re are used.
# usage: aggregate.py [--min-bb 3] [--by comp|proj]   -> prints markdown, writes results/table2_*.md
import argparse, re, sqlite3
from collections import defaultdict
from pathlib import Path

W = Path.home() / "ReLL-exp/bindiff/coreutils"  # copy of bindiff_coreutils95_Oc/scripts/aggregate.py, only W changed
ARCHS = ["arm32", "arm64", "mips32", "mips64", "ppc32", "ppc64", "x86", "x64"]
NAME = re.compile(r"^(?P<a>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-O0_(?P<bin>.+?)(\.re)?_vs_(?P<b>[a-z]+\d+)-(?P=comp)-(?P=ver)-O3_(?P=bin)(\.re)?\.BinDiff$")
ap = argparse.ArgumentParser(); ap.add_argument("--min-bb", type=int, default=3); ap.add_argument("--by", choices=["comp"]); ap.add_argument("--ppc64-prefix", action="store_true"); ap.add_argument("--archs", default="arm32,arm64,mips32,mips64,ppc32,ppc64,x86,x64")
args = ap.parse_args()
ARCHS = args.archs.split(",")


NF = {}


def norm(name, arch):
    """ppc64 ELFv1 entry symbols carry one extra prefix: '.' in the source binary, '_' in the x86 .re (IDA renames
    '.'). Strip it for ppc64 only (--ppc64-prefix); every other arch keeps the paper's exact name1 = name2 rule."""
    if args.ppc64_prefix and arch == "ppc64" and name[:1] in "._":
        return name[1:]
    return name


def scores(kind):
    out = {}
    for f in (W / "diff" / kind).glob("*.BinDiff"):
        m = NAME.match(f.name)
        if not m: continue
        con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        d0 = m.groupdict()
        rows = con.execute("SELECT name1, name2, similarity FROM function WHERE basicblocks >= ?", (args.min_bb,)).fetchall()
        sims = [x for n1, n2, x in rows if norm(n1, d0["a"]) == norm(n2, d0["b"])]
        v, nf = (sum(sims) / len(sims) if sims else None), len(sims)
        NF[(kind,) + tuple(m.groupdict()[x] for x in ("a", "b", "comp", "ver", "bin"))] = nf
        con.close()
        if v is not None:
            d = m.groupdict(); out[(d["a"], d["b"], d["comp"], d["ver"], d["bin"])] = v
    return out


before, after = scores("orig"), scores("re")
keys = sorted(set(before) & set(after))
subsets = {"all": keys}
if args.by == "comp": subsets = {c: [k for k in keys if k[2] == c] for c in ("gcc", "clang")}
mean = lambda xs: sum(xs) / len(xs) if xs else None
fmt = lambda x: "-" if x is None else f"{x:.3f}"
pct = lambda x: "-" if x is None else f"{x * 100:.0f}%"
lines = [f"archs {','.join(ARCHS)}; ppc64 prefix strip {args.ppc64_prefix}; min basicblocks {args.min_bb}; pairs: orig {len(before)}, re {len(after)}, both {len(keys)}", ""]
for name, ks in subsets.items():
    cell = defaultdict(lambda: ([], []))
    for k in ks:
        cell[(k[0], k[1])][0].append(before[k]); cell[(k[0], k[1])][1].append(after[k])
    B = {c: mean(v[0]) for c, v in cell.items()}; A = {c: mean(v[1]) for c, v in cell.items()}
    I = {c: (A[c] - B[c]) / B[c] for c in B if B[c]}
    lines += [f"### {name} ({len(ks)} pairs)", "",
              "| O0 \\ O3 | " + " | ".join(f"{b} B / A / Inc" for b in ARCHS) + " | AVG B / A / Inc |",
              "| --- |" + " --- |" * (len(ARCHS) + 1)]
    for a in ARCHS + ["AVG"]:
        row = []
        for b in ARCHS + ["AVG"]:
            cs = [(x, y) for x in (ARCHS if a == "AVG" else [a]) for y in (ARCHS if b == "AVG" else [b]) if (x, y) in B]
            bb, aa, ii = mean([B[c] for c in cs]), mean([A[c] for c in cs]), mean([I[c] for c in cs if c in I])
            row.append(f"{fmt(bb)} / {fmt(aa)} / {pct(ii)}")
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    n = defaultdict(int)
    for k in ks: n[(k[0], k[1])] += 1
    lines += ["", f"pairs per cell: min {min(n.values()) if n else 0}, max {max(n.values()) if n else 0}", "",
              "Median valid functions per pair (orig / re), O0 rows x O3 columns:", "",
              "| O0 \\ O3 | " + " | ".join(ARCHS) + " |", "| --- |" + " --- |" * len(ARCHS)]
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else 0
    for a in ARCHS:
        lines.append(f"| {a} | " + " | ".join(f"{med([NF[('orig',) + k] for k in ks if k[:2] == (a, b)])} / {med([NF[('re',) + k] for k in ks if k[:2] == (a, b)])}" for b in ARCHS) + " |")
    lines.append("")
text = "\n".join(lines)
print(text)
(W / "results").mkdir(exist_ok=True)
(W / "results" / f"table2_minbb{args.min_bb}{'_by_' + args.by if args.by else ''}{'_ppc64prefix' if args.ppc64_prefix else ''}_{len(ARCHS)}arch.md").write_text(text + "\n")
