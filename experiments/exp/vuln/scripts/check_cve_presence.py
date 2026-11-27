"""Which CVE query/target functions are defined in each lifted module (.ll) and in each Oc .re (nm T)."""
import re
import subprocess
from pathlib import Path

V = Path("/artifact/rell/workspace/exp/vuln")
FUNCS = ["BN_bn2dec", "BN_dec2bn", "BN_hex2bn", "CMS_decrypt", "EVP_EncodeUpdate", "EVP_EncryptUpdate",
         "MDC2_Update", "PKCS7_dataDecode", "SRP_VBASE_get_by_user", "X509_NAME_oneline"]
BINS = ["NETGEAR_R7000_1.0.2h_arm32", "openssl_1.0.2d_arm32", "openssl_1.0.2d_mips32", "openssl_1.0.2d_x64",
        "openssl_1.0.2d_x86", "TP-Link_Deco-M4_1.0.2d_mips32"]

rows = []
for b in BINS:
    name = f"libcrypto.so.1.0.0_{b}"
    ll = (V / "lift/vuln" / f"{name}.ll").read_text(errors="ignore")
    defined = set(re.findall(r'^define [^@]*@"?([^"(]+)"?\(', ll, re.M))
    nm = subprocess.run(["nm", "--defined-only", str(V / "re_Oc/vuln" / f"{name}.re")], capture_output=True, text=True).stdout
    re_syms = {l.split()[-1] for l in nm.splitlines() if len(l.split()) == 3 and l.split()[1] in "Tt"}
    rows.append((b, len(defined), len(re_syms), ["".join(("L" if f in defined else "-", "R" if f in re_syms else "-")) for f in FUNCS]))
print("binary".ljust(32), "ll_defs re_T ", " ".join(f[:10].ljust(10) for f in FUNCS))
for b, nd, nr, marks in rows:
    print(b.ljust(32), str(nd).rjust(7), str(nr).rjust(5), " ".join(m.ljust(10) for m in marks))
