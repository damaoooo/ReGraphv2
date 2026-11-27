"""S3 step 0: collect the small per-binary tables from the S2 feature shards (read-only on the delivery).

For every shard tar of the 4 groups, stream it once and keep, per binary:
  flowchart.csv  (Talos flowchart: >=5-BB functions with hashopcodes)       -> flowchart_<group>.parquet
  functions.json (every IDA function: fva, name, bb_num)                     -> functions_<group>.parquet
  catalog1_128.csv -> per function: catalog1_ok (a non-empty list of integer hashes), raw size column
                                                                             -> catalog1_<group>.parquet
The big json files (acfg_disasm / acfg_features / fss) are not read: rell.ida's worker refuses to finish unless each
covers exactly the requested function set, and S2 ran --all-functions, so they cover every row of functions.json.
usage: collect.py <out dir> [workers]
"""
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

import os
# inline ablation copy (s3_inline): FEATURES_ROOT / GROUP_INFIX select the delivery; tables keep the standard names
ROOT = Path(os.environ.get('FEATURES_ROOT', '/artifact/rell/workspace/data/ida-features-inline'))
_INF = os.environ.get('GROUP_INFIX', '_inline')
GROUPS = [f'dataset1{_INF}_original', f'dataset1{_INF}_Oc', f'coreutils{_INF}_original', f'coreutils{_INF}_Oc']
OUTNAME = {g: g.replace(_INF, '') if _INF else g for g in GROUPS}
csv.field_size_limit(1 << 30)


def catalog_ok(s):
    s = (s or '').strip()
    if not s or s.startswith('['):  # author sentinel, e.g. "['min_function_size_error']"
        return False
    parts = s.split(';')
    return all(p.strip().lstrip('-').isdigit() for p in parts)


def one_shard(args):
    group, path = args
    flow, funcs, cat, jobs = [], [], [], []
    p = subprocess.Popen(['zstd', '-dc', str(path)], stdout=subprocess.PIPE)
    configs = {}
    with tarfile.open(fileobj=p.stdout, mode='r|') as t:
        for m in t:
            if not m.isfile():
                continue
            parts = m.name.split('/')
            key, name = parts[0], parts[-1]
            if len(parts) == 2 and name == 'config.json':
                configs[key] = json.loads(t.extractfile(m).read())['idb_path']
            if len(parts) != 3 or parts[1] != 'outputs':
                continue
            data = t.extractfile(m).read()
            if name == 'flowchart.csv':
                d = pd.read_csv(io.BytesIO(data), dtype=str)
                d['key'] = key
                flow.append(d)
            elif name == 'functions.json':
                d = pd.DataFrame(json.loads(data))
                d['key'] = key
                funcs.append(d)
            elif name == 'catalog1_128.csv':
                rows = list(csv.DictReader(io.StringIO(data.decode())))
                cat.append(pd.DataFrame({'key': key, 'idb_path': [r['path'] for r in rows],
                                         'fva': [r['address'] for r in rows],
                                         'catalog1_ok': [catalog_ok(r['catalog_hash_list']) for r in rows],
                                         'catalog1_size_field': [r['size'] for r in rows]}))
    if p.wait() != 0:
        raise RuntimeError(f'zstd failed on {path}')
    funcs = pd.concat(funcs, ignore_index=True) if funcs else pd.DataFrame()
    if len(funcs):
        funcs['idb_path'] = funcs.key.map(configs)
        assert funcs.idb_path.notna().all(), path
    return group, (pd.concat(flow, ignore_index=True) if flow else pd.DataFrame(), funcs,
                   pd.concat(cat, ignore_index=True) if cat else pd.DataFrame())


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    # inline delivery: each part is its own dir (<part>/<group>/features/*.tar.zst, e.g. dataset1_inline_original_test and
    # _trval), only parts with UPLOAD_COMPLETE are read; groups with no complete part yet are skipped (rerun later)
    def shards(g):
        found = sorted(ROOT.glob(f'{g}/features/*.tar.zst'))
        for part in sorted(ROOT.iterdir()):
            if part.is_dir() and (part / 'UPLOAD_COMPLETE.txt').exists():
                found += sorted((part / g / 'features').glob('*.tar.zst'))
        return found
    tasks = [(g, p) for g in GROUPS for p in shards(g)]
    present = {g for g, _ in tasks}
    print('groups with shards:', sorted(present), 'missing:', sorted(set(GROUPS) - present), flush=True)
    acc = {g: ([], [], []) for g in GROUPS}
    with Pool(workers) as pool:
        for i, (g, (fl, fu, ca)) in enumerate(pool.imap_unordered(one_shard, tasks), 1):
            acc[g][0].append(fl); acc[g][1].append(fu); acc[g][2].append(ca)
            print(f'{i}/{len(tasks)} {g}', flush=True)
    for g in GROUPS:
        if g not in present:
            continue
        for name, parts in zip(['flowchart', 'functions', 'catalog1'], acc[g]):
            d = pd.concat([x for x in parts if len(x)], ignore_index=True)
            d.to_parquet(out / f'{name}_{OUTNAME[g]}.parquet', index=False)
            print(g, name, len(d), flush=True)


if __name__ == '__main__':
    main()
