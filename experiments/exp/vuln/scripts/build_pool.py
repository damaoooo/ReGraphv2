"""S12: Marcelli Dataset-Vulnerability searches on features (creation notebook logic).

Pool of a target = every function of the target's Talos flowchart (>= 5 basic blocks, original binary), as
pairs_testing_Dataset-Vulnerability.csv. Queries = the CVE functions of the 4 openssl 1.0.2d builds (from their
flowchart). The Oc arm uses the same functions found by name in the Oc .re (IDA functions.json of the .re job, all
functions): IDA prefixes dummy-looking symbols of the .re with '_' (sub_3D4D4 -> _sub_3D4D4), which is undone.
Writes pool/{pool.csv, queries.csv, searches.csv, summary.json}.
"""
import json
import subprocess
import re
from pathlib import Path

import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
PRE = 'IDBs/Dataset-Vulnerability/libcrypto.so.1.0.0_'
TARGETS = {
    'NETGEAR_R7000': ('NETGEAR_R7000_1.0.2h_arm32',
                      ['BN_bn2dec', 'CMS_decrypt', 'MDC2_Update', 'PKCS7_dataDecode']),
    'TP-Link_Deco-M4': ('TP-Link_Deco-M4_1.0.2d_mips32',
                        ['BN_bn2dec', 'BN_dec2bn', 'BN_hex2bn', 'CMS_decrypt', 'EVP_EncodeUpdate', 'EVP_EncryptUpdate',
                         'PKCS7_dataDecode', 'SRP_VBASE_get_by_user', 'X509_NAME_oneline']),
}
QUERIES = {'x86': 'openssl_1.0.2d_x86', 'x64': 'openssl_1.0.2d_x64', 'arm32': 'openssl_1.0.2d_arm32',
           'mips32': 'openssl_1.0.2d_mips32'}
DUMMY = re.compile(r'^_((sub|loc|locret|off|seg|asc|byte|word|dword|qword|unk|j|nullsub|def|flt|dbl|stru|algn)_[0-9A-Fa-f]+)$')


def jobs(variant):
    """idb_path -> outputs dir of the complete rell.ida job."""
    out = {}
    for c in (V / 'talos' / f'out_{variant}').glob('*/complete.json'):
        d = json.load(open(c))
        res = json.load(open(next(c.parent.glob('attempt-*/result.json'))))
        idb = res.get('idb_path') or d.get('idb_path') or res['settings']['idb_path']
        out[idb] = next(c.parent.glob('attempt-*/outputs'))
    return out


def defined_symbols(re_path):
    """Functions the .re defines (nm T/t). Functions the lifter rejected are only declared in the IR, and IDA shows
    them in the .re as one-block extern stubs, which must not count as present."""
    out = subprocess.run(['nm', '--defined-only', str(re_path)], capture_output=True, text=True, check=True).stdout
    return {p[2] for p in (l.split() for l in out.splitlines()) if len(p) == 3 and p[1] in 'Tt'}


def names(outdir, undo_dummy, keep=None):
    m = {}
    for r in json.load(open(outdir / 'functions.json')):
        n = r['name']
        if undo_dummy:
            mm = DUMMY.match(n)
            n = mm.group(1) if mm else n
        if keep is not None and n not in keep:
            continue
        m.setdefault(n, []).append((r['fva'], r['bb_num']))
    return m


def re_names(jc, idb):
    re_path = V / 're_Oc_fix3/vuln' / (idb.split('/')[-1][:-len('.i64')] + '.re')
    return names(jc[idb], True, defined_symbols(re_path))


def main():
    jo, jc = jobs('original'), jobs('Oc')
    flow = pd.read_csv(V / 'talos/out_original/flowchart.csv')
    pool_rows, query_rows, summary = [], [], {}
    for t, (b, _) in TARGETS.items():
        idb = PRE + b + '.i64'
        rn = re_names(jc, idb)
        f = flow[flow.idb_path == idb]
        for r in f.itertuples():
            hit = rn.get(r.func_name, [])
            pool_rows.append(dict(target=t, func_name=r.func_name, fva_orig=r.fva, bb_orig=r.bb_num,
                                  fva_re=hit[0][0] if len(hit) == 1 else None, bb_re=hit[0][1] if len(hit) == 1 else None,
                                  re_matches=len(hit)))
    for qa, b in QUERIES.items():
        idb = PRE + b + '.i64'
        rn = re_names(jc, idb)
        f = flow[flow.idb_path == idb]
        for fn in sorted({x for _, fs in TARGETS.values() for x in fs}):
            o = f[f.func_name == fn]
            hit = rn.get(fn, [])
            query_rows.append(dict(qarch=qa, func_name=fn, fva_orig=o.fva.iloc[0] if len(o) == 1 else None,
                                   bb_orig=int(o.bb_num.iloc[0]) if len(o) == 1 else None,
                                   fva_re=hit[0][0] if len(hit) == 1 else None, bb_re=hit[0][1] if len(hit) == 1 else None))
    pool, queries = pd.DataFrame(pool_rows), pd.DataFrame(query_rows)
    searches = []
    for t, (_, fs) in TARGETS.items():
        for qa in QUERIES:
            for fn in fs:
                q = queries[(queries.qarch == qa) & (queries.func_name == fn)].iloc[0]
                p = pool[(pool.target == t) & (pool.func_name == fn)]
                searches.append(dict(target=t, qarch=qa, func_name=fn,
                                     orig_ok=q.fva_orig is not None and len(p) == 1,
                                     oc_ok=q.fva_re is not None and len(p) == 1 and p.fva_re.iloc[0] is not None))
    searches = pd.DataFrame(searches)
    out = V / 'pool'
    out.mkdir(exist_ok=True)
    pool.to_csv(out / 'pool.csv', index=False)
    queries.to_csv(out / 'queries.csv', index=False)
    searches.to_csv(out / 'searches.csv', index=False)
    for t in TARGETS:
        p = pool[pool.target == t]
        summary[t] = dict(pool=len(p), pool_in_re=int(p.fva_re.notna().sum()), ambiguous_re=int((p.re_matches > 1).sum()),
                          dup_names=int(p.func_name.duplicated().sum()))
    summary['searches'] = dict(total=len(searches), orig_ok=int(searches.orig_ok.sum()), oc_ok=int(searches.oc_ok.sum()),
                               both_ok=int((searches.orig_ok & searches.oc_ok).sum()))
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
    print(json.dumps(summary, indent=1))
    print(queries.to_string())
    print(searches[~(searches.orig_ok & searches.oc_ok)].to_string())


if __name__ == '__main__':
    main()
