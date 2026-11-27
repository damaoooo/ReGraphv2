"""Inline ablation, DEJINA pools (the main rule of s3/pool_dejina.py, cpu_seed42_dejina): drop the rows whose Hex-Rays
pseudocode failed on either input side (original / Oc), then drop singleton groups again. The keys.parquet row space is
unchanged; each new pool is a directory with a link to the keys and its own pool_rows.npy, so s3_inline/sample.py
(POOL_OUT=<dir>) samples it unchanged.
  A  inline full pool:  pools-inline/<ds> minus dejina-pseudo-inline failures       -> pools-inline-dejina/<ds>/
  B  common subset:     pools-common/<ver>/<ds> minus rows failed in EITHER version on EITHER side
                        (noinline failures = pools/<ds>/pool_report.json r2b dropped_rows_failed, the main DEJINA rule;
                         inline failures = A), singletons dropped     -> pools-common-dejina/{noinline,inline}/<ds>/
Every inline record is checked against the inline keys (row i, fva / re_fva, key = sha256(idb_path)[:20]); every pool
row must appear exactly once per side.
usage: pool_dejina.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
X = Path('/artifact/rell/workspace/data/dejina-pseudo-inline')
GROUP = {'dataset1': ['project', 'library', 'function_name'], 'coreutils': ['program', 'function_name']}


def drop_singletons(k, keep, gcols):
    kk = k[keep]
    single = kk.row[kk.groupby(gcols).row.transform('size') < 2].to_numpy()
    keep[single] = False
    return single


def link_pool(d, keys, rows, report):
    d.mkdir(parents=True, exist_ok=True)
    (d / 'keys.parquet').unlink(missing_ok=True)
    (d / 'keys.parquet').symlink_to(keys)
    np.save(d / 'pool_rows.npy', rows.astype(np.uint32))
    (d / 'pool_report.json').write_text(json.dumps(report, indent=1))


for ds, gcols in GROUP.items():
    # A: inline full pool
    k = pd.read_parquet(EXP / 'pools-inline' / ds / 'keys.parquet')
    assert (k.row.to_numpy() == np.arange(len(k))).all()
    pool = np.load(EXP / 'pools-inline' / ds / 'pool_rows.npy')
    assert (pool == np.arange(len(k))).all()
    jkey = k.idb_path.map(lambda s: hashlib.sha256(s.encode()).hexdigest()[:20]).to_numpy()
    failed = {}
    for v, col in (('original', 'fva'), ('Oc', 're_fva')):
        fv = k[col].str.lower().to_numpy()
        seen = np.zeros(len(k), np.int32)
        bad = set()
        for f in sorted((X / f'{ds}_inline_{v}' / v).glob('*.jsonl')):
            for line in f.read_text().splitlines():
                r = json.loads(line)
                i = r['i']
                assert r['dataset'] == ds and r['variant'] == v and 0 <= i < len(k), r
                assert r['key'] == jkey[i] and r['fva'].lower() == fv[i], (ds, v, i)
                seen[i] += 1
                if not r.get('code'):
                    bad.add(i)
        assert (seen == 1).all(), (ds, v, int((seen == 0).sum()), int((seen > 1).sum()))
        tsv = pd.read_csv(X / f'{ds}_inline_{v}' / 'failed.tsv', sep='\t')
        assert set(tsv.i) == bad, (ds, v, 'failed.tsv disagrees with the jsonl')
        failed[v] = bad
    drop = failed['original'] | failed['Oc']
    keep = np.ones(len(k), bool)
    keep[sorted(drop)] = False
    single = drop_singletons(k, keep, gcols)
    rows = np.flatnonzero(keep)
    rep = {'rule': 'inline pool minus DEJINA decompile failures (either side), singletons dropped (s3/pool_dejina.py rule)',
           'before': len(k), 'failed_original': len(failed['original']), 'failed_Oc': len(failed['Oc']),
           'failed_union': len(drop), 'singletons': len(single), 'pool_rows': len(rows),
           'groups': int(k.iloc[rows].groupby(gcols).ngroups),
           'dropped_rows_failed': sorted(int(x) for x in drop), 'dropped_rows_singleton': sorted(int(x) for x in single)}
    link_pool(EXP / 'pools-inline-dejina' / ds, EXP / 'pools-inline' / ds / 'keys.parquet', rows, rep)
    print(ds, 'A inline', {x: rep[x] for x in ('before', 'failed_original', 'failed_Oc', 'failed_union', 'singletons', 'pool_rows', 'groups')}, flush=True)

    # B: common subset
    main_failed = set(json.loads((EXP / 'pools' / ds / 'pool_report.json').read_text())['r2b']['dropped_rows_failed'])
    cn = pd.read_parquet(EXP / 'pools-common/noinline' / ds / 'keys.parquet')
    ci = pd.read_parquet(EXP / 'pools-common/inline' / ds / 'keys.parquet')
    assert (cn.row.to_numpy() == np.arange(len(cn))).all() and (ci.row.to_numpy() == np.arange(len(ci))).all()
    assert (cn[['bin', 'function_name']].to_numpy() == ci[['bin', 'function_name']].to_numpy()).all()
    for v in ('noinline', 'inline'):
        assert (np.load(EXP / 'pools-common' / v / ds / 'pool_rows.npy') == np.arange(len(cn))).all()
    bad_n = cn.pool_row.isin(main_failed).to_numpy()
    bad_i = ci.pool_row.isin(drop).to_numpy()
    keep = ~(bad_n | bad_i)
    single = drop_singletons(cn, keep, gcols)
    rows = np.flatnonzero(keep)
    rep = {'rule': 'common subset minus rows whose DEJINA pseudocode failed in either version on either side; singletons dropped',
           'before': len(cn), 'failed_noinline': int(bad_n.sum()), 'failed_inline': int(bad_i.sum()),
           'failed_union': int((bad_n | bad_i).sum()), 'singletons': len(single), 'pool_rows': len(rows),
           'groups': int(cn.iloc[rows].groupby(gcols).ngroups)}
    for v in ('noinline', 'inline'):
        link_pool(EXP / 'pools-common-dejina' / v / ds, EXP / 'pools-common' / v / ds / 'keys.parquet', rows, rep)
    print(ds, 'B common', {x: rep[x] for x in rep if x != 'rule'}, flush=True)
