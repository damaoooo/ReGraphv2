"""Pool coverage of the MMAT_GENERATED tier: per pool row, lifted (by fva), name equal to the pool name, symbol defined in .re."""
import json, subprocess, sys, collections
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
ds = sys.argv[1]
W = '/artifact/rell/workspace'
k = pd.read_parquet(f'{W}/exp/pools/{ds}/keys.parquet')
def one(b):
    base = f'{W}/data/mgen/{ds}/ll/{b}'
    try:
        r = json.load(open(base + '.ll.lift.json'))
    except Exception:
        return b, None, None, None
    recs = {int(f['ea'], 16): f for f in r['functions']}
    syms = set()
    try:
        out = subprocess.run(['nm', '--defined-only', base + '.re'], capture_output=True, text=True).stdout
        syms = {l.split()[-1] for l in out.splitlines() if ' T ' in l or ' t ' in l}
    except Exception:
        pass
    return b, r['status'], recs, syms
res = {}
with ThreadPoolExecutor(32) as ex:
    for b, st, recs, syms in ex.map(one, sorted(k.bin.unique())):
        res[b] = (st, recs, syms)
c = collections.Counter(); bad = []
status = []
for row in k.itertuples():
    st, recs, syms = res[row.bin]
    if st != 'ok':
        s = 'build_not_ok'
    else:
        f = recs.get(int(row.fva, 16))
        if f is None: s = 'fva_not_in_lift'
        elif f['status'] != 'lifted': s = 'func_' + f['status'] + ':' + str(f.get('reason'))
        elif f['name'] != row.function_name: s = 'name_mismatch'
        elif f['llvm_name'] not in syms and f['llvm_name'].replace('.debug_line', '_debug_line').replace('.L', '_L', 1) not in syms: s = 'not_in_re'
        else: s = 'ok'
    c[s] += 1; status.append(s)
    if s != 'ok' and len(bad) < 15: bad.append((row.row, row.bin, row.function_name, s))
k['mgen_status'] = status
k[['row', 'bin', 'function_name', 'fva', 'mgen_status']].to_csv(f'{W}/exp/mgen/coverage_{ds}.tsv', sep='\t', index=False)
print(ds, len(k), dict(c)); print(bad)
