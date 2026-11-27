"""S12: lift records (lift_fix3, c25aced) of the CVE functions in the 6 binaries -> scores/cve_lift_fix3.json."""
import json
from pathlib import Path

V = Path('/artifact/rell/workspace/exp/vuln')
FUNCS = ['BN_bn2dec', 'BN_dec2bn', 'BN_hex2bn', 'CMS_decrypt', 'EVP_EncodeUpdate', 'EVP_EncryptUpdate', 'MDC2_Update',
         'PKCS7_dataDecode', 'SRP_VBASE_get_by_user', 'X509_NAME_oneline']
out = {}
for f in sorted((V / 'lift_fix3/vuln').glob('*.lift.json')):
    d = json.load(open(f))
    b = f.name.replace('libcrypto.so.1.0.0_', '').replace('.ll.lift.json', '')
    recs = {r['name']: r for r in d['functions'] if r['name'] in FUNCS}
    out[b] = {'lifter_id': d['lifter_id'], 'functions': {n: {k: v for k, v in r.items() if k not in ('name', 'ea', 'segment', 'llvm_name')}
                                                          for n, r in sorted(recs.items())}}
    for n, r in sorted(recs.items()):
        if r.get('status') != 'lifted' or len(r) > 5:
            print(b, n, {k: v for k, v in r.items() if k not in ('name', 'segment', 'llvm_name')})
(V / 'scores/cve_lift_fix3.json').write_text(json.dumps(out, indent=1))
