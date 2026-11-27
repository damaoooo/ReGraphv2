"""Semantic diff of two rell.ida output dirs of the same binary (JSON per function, catalog1 without the time column)."""
import csv
import json
import sys
from pathlib import Path

a, b = Path(sys.argv[1]), Path(sys.argv[2])


def strip(o):  # per-function extraction timings are not features
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k != 'elapsed_time'}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


for f in sorted(a.glob('*.json')):
    x, y = strip(json.load(open(f))), strip(json.load(open(b / f.name)))
    if x == y:
        print(f.name, 'identical (parsed)')
        continue
    (ka,), (kb,) = x.keys(), y.keys()
    xa, yb = x[ka], y[kb]
    diff = [k for k in set(xa) | set(yb) if xa.get(k) != yb.get(k)]
    print(f.name, 'differs in', len(diff), 'functions/keys, e.g.', sorted(diff)[:5])
    if diff:
        k = sorted(diff)[0]
        for field in set(xa.get(k, {})) | set(yb.get(k, {})) if isinstance(xa.get(k), dict) else []:
            if xa[k].get(field) != yb[k].get(field):
                print('   field', field, str(xa[k].get(field))[:200], '|', str(yb[k].get(field))[:200])
ra = {r[1]: r[:4] for r in csv.reader(open(a / 'catalog1_128.csv'))}
rb = {r[1]: r[:4] for r in csv.reader(open(b / 'catalog1_128.csv'))}
print('catalog1 (path,address,size,hashes):', 'identical' if ra == rb else f'{sum(ra.get(k) != rb.get(k) for k in set(ra) | set(rb))} rows differ')
