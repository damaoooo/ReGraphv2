"""Lift status/reason of every CVE function in every vuln module, from <name>.ll.lift.json."""
import json
from pathlib import Path

V = Path("/artifact/rell/workspace/exp/vuln")
FUNCS = ["BN_bn2dec", "BN_dec2bn", "BN_hex2bn", "CMS_decrypt", "EVP_EncodeUpdate", "EVP_EncryptUpdate",
         "MDC2_Update", "PKCS7_dataDecode", "SRP_VBASE_get_by_user", "X509_NAME_oneline"]
for f in sorted((V / "lift/vuln").glob("*.lift.json")):
    d = json.load(open(f))
    by = {}
    for r in d["functions"]:
        by.setdefault(r["name"], []).append(r)
    statuses = {}
    for r in d["functions"]:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    print(f.name.replace("libcrypto.so.1.0.0_", "").replace(".ll.lift.json", ""), statuses)
    for fn in FUNCS:
        for r in by.get(fn, [{"status": "ABSENT_IN_IDA"}]):
            if r["status"] != "lifted":
                print("   ", fn, {k: v for k, v in r.items() if k not in ("name",)})
