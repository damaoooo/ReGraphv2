"""rell.ida manifests for the 6 vuln binaries: original files and their Oc .re (same idb_path naming as Marcelli)."""
import json
import os

V = "/artifact/rell/workspace/exp/vuln"
names = sorted(os.listdir(f"{V}/inputs/vuln"))
os.makedirs(f"{V}/talos", exist_ok=True)
orig = [{"path": f"{V}/inputs/vuln/{n}", "idb_path": f"IDBs/Dataset-Vulnerability/{n}.i64"} for n in names]
oc = [{"path": f"{V}/re_Oc_fix3/vuln/{n}.re", "idb_path": f"IDBs/Dataset-Vulnerability/{n}.i64", "variant": "Oc"} for n in names]
json.dump(orig, open(f"{V}/talos/manifest_original.json", "w"), indent=1)
json.dump(oc, open(f"{V}/talos/manifest_Oc.json", "w"), indent=1)
print(len(orig), len(oc))
