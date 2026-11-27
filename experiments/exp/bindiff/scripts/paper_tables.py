# Paper-format Table 2 (BinDiff before/after lifting + re-optimization + recompilation), one table per study
# (GCC + Clang combined); studies = (dataset, re-optimization level) pairs in STUDIES (only those with results). Combined pools both compilers' pairs per cell. Same computation as LinkerLocalityTest/6_diff_result.py
# --min-basicblocks 3: per BinDiff pair AVG(similarity) over matched functions with name1 = name2 AND basicblocks >= 3;
# a cell (O0 arch row, O3 arch column) is the equal-weight mean over its pairs; Inc = (after - before) / before per
# cell; AVG row/column = mean over the cells it covers (Before, After and Inc each averaged). Only pairs with a value
# on both sides count. Paper arches only (ARM32 ARM64 MIPS32 MIPS64 x86 x64), strict names.
# Per-pair scores are cached in <study>/results/pair_scores.json. Writes bindiff_paper_tables.{md,tex}.
import json, re, sqlite3
from collections import defaultdict
from pathlib import Path

BD = Path(__file__).resolve().parents[1]  # workspace/exp/bindiff
# current data only; gcc and clang combined (inlining is off, so the table is not split by compiler: user, 2026-11-04)
STUDIES = [("Dataset-1", "Oc", BD / "dataset1"), ("Coreutils 9.5", "Oc", BD / "coreutils")]
ARCHS = ["arm32", "arm64", "mips32", "mips64", "x86", "x64"]
LABEL = {"arm32": "ARM32", "arm64": "ARM64", "mips32": "MIPS32", "mips64": "MIPS64", "x86": "x86", "x64": "x64"}
NAME = re.compile(r"^(?P<a>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-O0_(?P<bin>.+?)(\.re)?_vs_(?P<b>[a-z]+\d+)-(?P=comp)-(?P=ver)-O3_(?P=bin)(\.re)?\.BinDiff$")
COMP = {"all": "GCC + Clang", "gcc": "GCC", "clang": "Clang"}


def pair_scores(study):
    cache = study / "results" / "pair_scores.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out = {}
    for kind in ("orig", "re"):
        for f in sorted((study / "diff" / kind).glob("*.BinDiff")):
            m = NAME.match(f.name)
            if not m: continue
            con = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            v = con.execute("SELECT AVG(similarity) FROM function WHERE name1 = name2 AND basicblocks >= 3").fetchone()[0]
            con.close()
            d = m.groupdict()
            out[f"{kind}|{d['a']}|{d['b']}|{d['comp']}|{d['ver']}|{d['bin']}"] = v
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def table(scores, comp):
    cell = defaultdict(lambda: ([], []))
    for k, v in scores.items():
        kind, a, b, c, ver, binary = k.split("|")
        if kind != "orig" or (comp != "all" and c != comp) or v is None: continue
        r = scores.get(f"re|{a}|{b}|{c}|{ver}|{binary}")
        if r is None: continue
        cell[(a, b)][0].append(v); cell[(a, b)][1].append(r)
    mean = lambda xs: sum(xs) / len(xs)
    B = {c: mean(x[0]) for c, x in cell.items()}; A = {c: mean(x[1]) for c, x in cell.items()}
    I = {c: (A[c] - B[c]) / B[c] for c in B}
    grid = {}
    for a in ARCHS + ["AVG"]:
        for b in ARCHS + ["AVG"]:
            cs = [(x, y) for x in (ARCHS if a == "AVG" else [a]) for y in (ARCHS if b == "AVG" else [b])]
            grid[(a, b)] = tuple(mean([D[c] for c in cs]) for D in (B, A, I))
    npairs = sum(len(cell[(a, b)][0]) for a in ARCHS for b in ARCHS)
    return grid, npairs


md, tex, summary = [], [], []
for name, level, study in STUDIES:
    if not (study / "diff" / "re").is_dir(): continue
    scores = pair_scores(study)
    for comp in ("all",):
        grid, npairs = table(scores, comp)
        title = f"BinDiff similarity scores before and after lifting, re-optimization ({level}), and recompilation — {name}, {COMP[comp]} ({npairs} binary pairs)"
        summary.append(f"| {name} | {level} | {COMP[comp]} | {npairs} | {grid[('AVG', 'AVG')][0]:.3f} | {grid[('AVG', 'AVG')][1]:.3f} | {grid[('AVG', 'AVG')][2] * 100:.0f}% |")
        md += [f"### {title}", "", "| O0 \\ O3 | " + " | ".join(f"{LABEL.get(b, b)} Before | After | Inc" for b in ARCHS + ["AVG"]) + " |",
               "| --- |" + " ---: | ---: | ---: |" * (len(ARCHS) + 1)]
        for a in ARCHS + ["AVG"]:
            md.append(f"| {LABEL.get(a, a)} | " + " | ".join(f"{grid[(a, b)][0]:.3f} | {grid[(a, b)][1]:.3f} | {grid[(a, b)][2] * 100:.0f}%" for b in ARCHS + ["AVG"]) + " |")
        md.append("")
        cols = "l" + "|rrr" * (len(ARCHS) + 1)
        tex += [r"\begin{table*}[t]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}",
                rf"\caption{{BinDiff similarity scores before and after lifting, re-optimization ({level}), and recompilation ({name}, {COMP[comp]}).}}",
                rf"\begin{{tabular}}{{l{cols}}}", r"\toprule",
                rf" & & \multicolumn{{{3 * (len(ARCHS) + 1)}}}{{c}}{{O3}} \\",
                " & & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{LABEL.get(b, b)}}}" for b in ARCHS + ["AVG"]) + r" \\",
                " & & " + " & ".join(["Before & After & Inc"] * (len(ARCHS) + 1)) + r" \\", r"\midrule"]
        for i, a in enumerate(ARCHS + ["AVG"]):
            lead = rf"\multirow{{{len(ARCHS)}}}{{*}}{{O0}}" if i == 0 else ""
            if a == "AVG": tex.append(r"\midrule")
            vals = " & ".join(f"{grid[(a, b)][0]:.3f} & {grid[(a, b)][1]:.3f} & {grid[(a, b)][2] * 100:.0f}\\%" for b in ARCHS + ["AVG"])
            tex.append(f"{lead} & {LABEL.get(a, a)} & {vals} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
md = ["## Summary (overall AVG cell)", "", "| Dataset | Re-opt | Compiler | Pairs | Before | After | Inc |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"] + summary + [""] + md
(BD / "bindiff_paper_tables.md").write_text("\n".join(md) + "\n")
(BD / "bindiff_paper_tables.tex").write_text("% needs \\usepackage{booktabs,multirow}\n" + "\n".join(tex) + "\n")
print("\n".join(md))
