# Table 2 for Dataset-1 / Oc, computed exactly like LinkerLocalityTest/6_diff_result.py: per BinDiff pair
# AVG(similarity) over matched functions with name1 = name2 AND basicblocks >= MIN_BB (paper: 3); each cell
# (O0 arch row, O3 arch column) averages its pairs with equal weight; Inc = (after - before) / before per cell; AVG
# row/column and the overall Inc are means over cells. Only pairs present (non-null) in both orig and re are used.
# usage: aggregate.py [--min-bb 3] [--by comp|proj]   -> prints markdown, writes results/table2_*.md
import argparse, re, sqlite3
from collections import defaultdict
from pathlib import Path

W = Path.home() / "ReLL-exp/bindiff/dataset1"  # copy of bindiff_Oc/scripts/aggregate.py: W and the lib->project map changed
ARCHS = ["arm32", "arm64", "mips32", "mips64", "x86", "x64"]
NAME = re.compile(r"^(?P<a>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-O0_(?P<bin>.+?)(\.re)?_vs_(?P<b>[a-z]+\d+)-(?P=comp)-(?P=ver)-O3_(?P=bin)(\.re)?\.BinDiff$")
ap = argparse.ArgumentParser(); ap.add_argument("--min-bb", type=int, default=3); ap.add_argument("--by", choices=["comp", "proj"])
args = ap.parse_args()
import json
PROJ = json.loads((W / "jobs/proj.json").read_text())  # lib -> project, written by setup.py


def scores(kind):
    out = {}
    for f in (W / "diff" / kind).glob("*.BinDiff"):
        m = NAME.match(f.name)
        if not m: continue
        con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        v = con.execute("SELECT AVG(similarity) FROM function WHERE name1 = name2 AND basicblocks >= ?", (args.min_bb,)).fetchone()[0]
        con.close()
        if v is not None:
            d = m.groupdict(); out[(d["a"], d["b"], d["comp"], d["ver"], d["bin"])] = v
    return out


before, after = scores("orig"), scores("re")
keys = sorted(set(before) & set(after))
subsets = {"all": keys}
if args.by == "comp": subsets = {c: [k for k in keys if k[2] == c] for c in ("gcc", "clang")}
if args.by == "proj": subsets = {p: [k for k in keys if PROJ[k[4]] == p] for p in sorted({PROJ[k[4]] for k in keys})}
mean = lambda xs: sum(xs) / len(xs) if xs else None
fmt = lambda x: "-" if x is None else f"{x:.3f}"
pct = lambda x: "-" if x is None else f"{x * 100:.0f}%"
lines = [f"min basicblocks {args.min_bb}; pairs: orig {len(before)}, re {len(after)}, both {len(keys)}", ""]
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
    lines += ["", f"pairs per cell: min {min(n.values()) if n else 0}, max {max(n.values()) if n else 0}", ""]
text = "\n".join(lines)
print(text)
(W / "results").mkdir(exist_ok=True)
(W / "results" / f"table2_minbb{args.min_bb}{'_by_' + args.by if args.by else ''}.md").write_text(text + "\n")
