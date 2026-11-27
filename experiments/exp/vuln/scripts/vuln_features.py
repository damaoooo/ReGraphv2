"""S12: baseline inputs (S5 layout) of the vuln rows for one arm, from the local rell.ida outputs (talos/out_<arm>).

Rows (pool/rows.csv, shared by both arms): every pool function of each target and the 40 query functions.
The original arm uses (idb_path, fva_orig), the Oc arm (idb_path, fva_re); rows without a defined function in the .re are
not part of the Oc arm. Writes feat/<arm>/{disasm,fss}/<base><suffix> ({idb: {arch, <fva>: ...}}), catalog.csv (the
catalog1_128 rows) and keys.csv (row, idb_path, fva, re_fva) as baselines/scripts/features.py does; a missing
feature is recorded in missing.json (no error), so the arm's coverage can be reported.
usage: vuln_features.py <original|Oc>
"""
import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
CODE = Path('/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell')
sys.path.insert(0, str(CODE))
from rell.merge_features import KINDS, usable  # noqa: E402

PRE = 'IDBs/Dataset-Vulnerability/libcrypto.so.1.0.0_'
TBIN = {'NETGEAR_R7000': 'NETGEAR_R7000_1.0.2h_arm32', 'TP-Link_Deco-M4': 'TP-Link_Deco-M4_1.0.2d_mips32'}
QBIN = {'x86': 'openssl_1.0.2d_x86', 'x64': 'openssl_1.0.2d_x64', 'arm32': 'openssl_1.0.2d_arm32',
        'mips32': 'openssl_1.0.2d_mips32'}


def rows():
    pool = pd.read_csv(V / 'pool/pool.csv')
    q = pd.read_csv(V / 'pool/queries.csv')
    a = pd.DataFrame({'role': 'candidate', 'target': pool.target, 'qarch': '', 'func_name': pool.func_name,
                      'idb_path': [PRE + TBIN[t] + '.i64' for t in pool.target], 'fva_orig': pool.fva_orig,
                      'fva_re': pool.fva_re})
    b = pd.DataFrame({'role': 'query', 'target': '', 'qarch': q.qarch, 'func_name': q.func_name,
                      'idb_path': [PRE + QBIN[x] + '.i64' for x in q.qarch], 'fva_orig': q.fva_orig, 'fva_re': q.fva_re})
    r = pd.concat([a, b], ignore_index=True)
    r.insert(0, 'row', range(len(r)))
    return r


def main(arm):
    r = rows()
    r.to_csv(V / 'pool/rows.csv', index=False)
    col = 'fva_orig' if arm == 'original' else 'fva_re'
    r = r[r[col].notna()]
    jobs = {}
    for c in (V / 'talos' / f'out_{arm}').glob('*/attempt-*/result.json'):
        jobs[json.load(open(c))['idb_path']] = c.parent / 'outputs'
    out = V / 'feat' / arm
    missing, catalog, header = [], [], None
    for idb, g in r.groupby('idb_path'):
        d = jobs[idb]
        base = Path(idb).name.removesuffix('.i64')
        addrs = sorted({a.lower() for a in g[col]}, key=lambda x: int(x, 16))
        for kind in ('disasm', 'fss'):
            _, suffix = KINDS[kind]
            src = list(d.glob('*' + suffix))
            assert len(src) == 1, (idb, kind, src)
            raw = json.load(open(src[0]))
            assert list(raw) == [idb]
            values = raw[idb]
            o = {'arch': values['arch']} if 'arch' in values else {}
            for a in addrs:
                if usable(values.get(a), kind):
                    o[a] = values[a]
                else:
                    missing.append({'idb_path': idb, 'fva': a, 'kind': kind})
            p = out / kind / f'{base}{suffix}'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({idb: o}))
        body = list(csv.reader(io.StringIO((d / 'catalog1_128.csv').read_text())))
        header, have = body[0], {x[1].lower(): x for x in body[1:]}
        for a in addrs:
            if a in have:
                catalog.append(have[a])
            else:
                missing.append({'idb_path': idb, 'fva': a, 'kind': 'catalog1'})
    with (out / 'catalog.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(catalog)
    keys = pd.DataFrame({'row': r.row, 'idb_path': r.idb_path, 'fva': r.fva_orig.fillna(''),
                         're_fva': r.fva_re.fillna('')})
    keys.to_csv(out / 'keys.csv', index=False)
    (out / 'missing.json').write_text(json.dumps(missing, indent=1))
    print(arm, 'rows', len(r), 'missing', len(missing), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
