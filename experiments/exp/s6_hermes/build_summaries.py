"""S6 (HermesSim round 2): build cfg_summary files from the S2 Talos IDA features, plus the workstation-side CSVs.

Function sets (plan S6 / request S2 section 4):
  dataset1_original  training / validation : Talos selection of the original binaries (talos/original/protocol)
  dataset1_Oc        training / validation : Talos selection of the Oc .re (talos/Oc/protocol)
  dataset1_{original,Oc} testing            : the S3 test pool (pools/dataset1/keys.parquet); original side uses fva,
                                             .re side uses re_fva; both named with the pool's function_name
  coreutils_{original,Oc} testing           : the S3 coreutils pool, same rule
Each summary is the dataset_summary.py / matched_summaries.py format: {idb_path: [{start_ea, func_name,
nodes: [[bb_va_hex, bb_len]], edges}]}, functions sorted by address. Blocks / edges come from the binary's
<bin>_acfg_features.json in the S2 shard; the block count is checked against the same shard's functions.json bb_num.
Shards are streamed read-only, one worker per shard.

Outputs under <out>:
  cfg_summary/<group>/<split>/<bin>_cfg_summary.json
  local_dbs/<variant>/Dataset-1/{training,validation,testing}_Dataset-1.csv, pairs/validation/validation_functions.csv
  local_dbs/<variant>/coreutils/testing_coreutils.csv       (workstation training / inference only)
  report.json
usage: build_summaries.py <out> [workers]   (workers 0 = reuse summaries.tsv, redo report + local CSVs)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
FEAT = Path('/artifact/rell/workspace/data/ida-features')
GROUPS = ['dataset1_original', 'dataset1_Oc', 'coreutils_original', 'coreutils_Oc']
NEED = {}  # group -> {idb_path: (split, {fva: name})}; set before forking


def hx(x):
    return hex(int(x, 16))


def protocol(variant, split):
    d = pd.read_csv(EXP / f'talos/{variant}/protocol/{split}_Dataset-1.csv', index_col=0, dtype={'func_name': str},
                    keep_default_na=False)
    return d


def pool(dataset, variant):
    k = pd.read_parquet(EXP / f'pools/{dataset}/keys.parquet')
    col = 'fva' if variant == 'original' else 're_fva'
    return pd.DataFrame({'idb_path': k.idb_path, 'fva': k[col].map(hx), 'func_name': k.function_name, 'pool_row': k.row})


def specs():
    out = {}
    for v in ('original', 'Oc'):
        for s in ('training', 'validation'):
            d = protocol(v, s)
            out[(f'dataset1_{v}', s)] = pd.DataFrame({'idb_path': d.idb_path, 'fva': d.fva.map(hx), 'func_name': d.func_name})
        out[(f'dataset1_{v}', 'testing')] = pool('dataset1', v)
        out[(f'coreutils_{v}', 'testing')] = pool('coreutils', v)
    return out


def one_shard(args):
    group, path, out = args
    need = NEED[group]
    keys = {hashlib.sha256(i.encode()).hexdigest()[:20]: i for i in need}
    rows, funcs = [], {}
    p = subprocess.Popen(['zstd', '-dc', str(path)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=p.stdout, mode='r|') as t:
        for m in t:
            parts = m.name.split('/')
            if not m.isfile():
                continue
            key = parts[0]
            idb = keys.get(key)  # job dir name = sha256(idb_path)[:20] (rell.ida), so member order does not matter
            if idb not in need or len(parts) != 3 or parts[1] != 'outputs':
                continue
            if parts[2] == 'functions.json':
                funcs.setdefault(key, {})['bb'] = {hx(f['fva']): f['bb_num'] for f in json.load(t.extractfile(m))}
            elif parts[2].endswith('_acfg_features.json'):
                funcs.setdefault(key, {})['acfg'] = json.load(t.extractfile(m))[idb]
            else:
                continue
            if len(funcs[key]) == 2:  # member order inside a job varies: build once both files are read
                split, want = need[idb]
                both = funcs.pop(key)
                obj, bbnum = both['acfg'], both['bb']
                miss = bad_bb = empty = 0
                finfos = []
                for fva, name in sorted(want.items(), key=lambda x: int(x[0], 16)):
                    f = obj.get(fva)
                    if f is None:
                        miss += 1
                        continue
                    nodes = [[hex(int(va)), bb['bb_len']] for va, bb in f['basic_blocks'].items()]
                    empty += not nodes
                    bad_bb += len(nodes) != bbnum.get(fva, -1)
                    finfos.append({'start_ea': fva, 'func_name': name, 'nodes': nodes, 'edges': f['edges']})
                d = Path(out) / 'cfg_summary' / group / split
                d.mkdir(parents=True, exist_ok=True)
                fp = d / (os.path.basename(idb)[:-4] + '_cfg_summary.json')
                with open(str(fp) + '.tmp', 'w') as fo:
                    json.dump({idb: finfos}, fo)
                os.replace(str(fp) + '.tmp', fp)
                rows.append({'group': group, 'split': split, 'idb_path': idb, 'wanted': len(want),
                             'written': len(finfos), 'missing': miss, 'bb_mismatch': bad_bb, 'empty': empty})
    p.wait()
    assert p.returncode == 0, path
    return rows


def local_dbs(out, sp):
    for v in ('original', 'Oc'):
        base = Path(out) / 'local_dbs' / v / 'Dataset-1'
        (base / 'pairs' / 'validation').mkdir(parents=True, exist_ok=True)
        for s in ('training', 'validation'):
            shutil.copyfile(EXP / f'talos/{v}/protocol/{s}_Dataset-1.csv', base / f'{s}_Dataset-1.csv')
        # generate_validation_csv.py: group id by func_name in file order
        val = pd.read_csv(base / 'validation_Dataset-1.csv', index_col=0, keep_default_na=False, dtype={'func_name': str})
        gid = {}
        groups = [gid.setdefault(n, len(gid)) for n in val.func_name]
        vf = val[['idb_path', 'fva']].copy()
        vf.insert(2, 'group', groups)
        vf.to_csv(base / 'pairs' / 'validation' / 'validation_functions.csv')
        sp[(f'dataset1_{v}', 'testing')].to_csv(base / 'testing_Dataset-1.csv', index=False)
        cu = Path(out) / 'local_dbs' / v / 'coreutils'
        cu.mkdir(parents=True, exist_ok=True)
        sp[(f'coreutils_{v}', 'testing')].to_csv(cu / 'testing_coreutils.csv', index=False)


def main(out, workers):
    sp = specs()
    for (g, s), d in sp.items():
        assert not d.duplicated(['idb_path', 'fva']).any(), (g, s)
        for idb, sub in d.groupby('idb_path'):
            assert idb not in NEED.setdefault(g, {}), ('binary in two splits', g, idb)
            NEED[g][idb] = (s, dict(zip(sub.fva, sub.func_name)))
    if workers > 0:
        tasks = [(g, p, out) for g in GROUPS for p in sorted((FEAT / g / 'features').glob('*.tar.zst'))]
        rows = []
        with Pool(workers) as pl:
            for r in pl.imap_unordered(one_shard, tasks):
                rows.extend(r)
        pd.DataFrame(rows).to_csv(Path(out) / 'summaries.tsv', sep='\t', index=False)
    rep = pd.read_csv(Path(out) / 'summaries.tsv', sep='\t')  # workers=0: only redo the report and local CSVs
    summary = {}
    for (g, s), d in sp.items():
        r = rep[(rep.group == g) & (rep.split == s)]
        summary[f'{g}/{s}'] = {'binaries_wanted': int(d.idb_path.nunique()), 'binaries_written': len(r),
                               'functions_wanted': len(d), 'functions_written': int(r.written.sum()),
                               'missing': int(r.missing.sum()), 'bb_mismatch': int(r.bb_mismatch.sum()),
                               'empty': int(r['empty'].sum())}
    local_dbs(out, sp)
    (Path(out) / 'report.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8)
