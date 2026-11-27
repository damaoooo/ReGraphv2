# plan S8: unpack Cluster's BinExports (~/Downloads/rell/workspace/data/binexport, Lumina-off IDA 9.4, O0/O3 builds) into the
# layout of the 10-27 Table 2 runs and write the diff job list (same pairing as bindiff_Oc/scripts/make_jobs.py):
#   <ds>/export/orig/<build>_<lib>.BinExport, <ds>/export/re/<build>_<lib>.re.BinExport
#   <ds>/jobs/diff.tsv   <primary>\t<secondary>\t<out dir>: for every (project, lib, compiler, version), O0 of each arch
#                        vs O3 of each arch, for originals (diff/orig) and .re (diff/re); <ds>/jobs/proj.json lib->project
# Every member is checked against the shard's .sha256 list. usage: setup.py <dataset1|coreutils>
import hashlib, json, re, sys, tarfile
from collections import defaultdict
from pathlib import Path

import zstandard

ds = sys.argv[1]
SRC = Path.home() / "Dataset-1/binexport"
W = Path.home() / "ReLL-exp/bindiff" / ds
NAME = re.compile(r"^(?P<ds>[a-z0-9]+)__(?P<var>original|Oc)__(?P<proj>[^_]+(?:_[^_]+)*?)__(?P<build>[a-z]+\d+-(?:gcc|clang)-[\d.]+-O[03])_(?P<lib>.+)\.BinExport$")
PAT = re.compile(r"^(?P<arch>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-(?P<opt>O[03])$")
groups, proj = defaultdict(lambda: defaultdict(list)), {}
n = 0
for var, kind in (("original", "orig"), ("Oc", "re")):
    out = W / "export" / kind
    out.mkdir(parents=True, exist_ok=True)
    for tar in sorted((SRC / f"{ds}_{var}" / "binexport").glob("*.tar.zst")):
        want = dict(reversed(l.split(None, 1)) for l in tar.with_suffix("").with_suffix(".sha256").read_text().split("\n") if l.strip())
        want = {k.strip().lstrip("./").split("/")[-1]: v for k, v in want.items()}
        with open(tar, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as z, tarfile.open(fileobj=z, mode="r|") as t:
            for m in t:
                if not m.isfile(): continue
                base = Path(m.name).name
                g = NAME.match(base)
                assert g, base
                data = t.extractfile(m).read()
                assert hashlib.sha256(data).hexdigest() == want[base], base
                d = g.groupdict()
                fn = f"{d['build']}_{d['lib']}" + (".re" if kind == "re" else "") + ".BinExport"
                (out / fn).write_bytes(data)
                n += 1
                if kind == "orig":
                    b = PAT.match(d["build"]).groupdict()
                    groups[(d["proj"], d["lib"], b["comp"], b["ver"])][b["opt"]].append(f"{d['build']}_{d['lib']}")
                    proj[d["lib"]] = d["proj"]
diffs = []
for key, opts in groups.items():
    for a in opts["O0"]:
        for b in opts["O3"]:
            for kind, suf in (("orig", ""), ("re", ".re")):
                diffs.append((key[0], W / f"export/{kind}/{a}{suf}.BinExport", W / f"export/{kind}/{b}{suf}.BinExport", W / f"diff/{kind}"))
big = {"z3": 2, "clamav": 1, "openssl": 1}  # heavy projects last
(W / "jobs").mkdir(exist_ok=True)
with open(W / "jobs/diff.tsv", "w") as fo:
    for p, a, b, o in sorted(diffs, key=lambda x: big.get(x[0], 0)):
        fo.write(f"{a}\t{b}\t{o}\n")
(W / "jobs/proj.json").write_text(json.dumps(proj, indent=1))
print(ds, n, "exports,", len(diffs), "diffs,", len(groups), "groups")
