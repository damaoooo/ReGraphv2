"""S5 step 1 (local, light): pull the baseline inputs out of the packed S2 IDA features, without unpacking everything.

For one feature group (dataset1_original, dataset1_Oc, coreutils_original, coreutils_Oc) it streams every shard and keeps
only the functions that are needed:
  train/val (Dataset-1 only): the Talos selection of the same input (talos/<variant>/protocol/features/<split>/
      selected_<split>_Dataset-1.json), written in the author layout that rell/prepare_neural.py and the Asm2vec
      preprocessing read: <code>/runs/<variant>/features/<split>/acfg_disasm_Dataset-1_<split>/<base>_acfg_disasm.json
      plus complete.json (output_hashes relative to the split dir, as fresh_pipeline.aggregate writes it).
  test pool: pools/<dataset>/keys.parquet rows; original uses (idb_path, fva), Oc uses (idb_path, re_fva). Written to
      baselines/pool/<dataset>/<variant>/{disasm,fss}/<key>_<file> (one {idb: {arch, <fva>: ...}} JSON per binary) and
      catalog.csv (all catalog1_128 rows of pool functions).
Every requested function must be present with the author schema (rell.merge_features.usable); a miss is a hard error.
Inputs are verified against each job's complete.json output hashes as they are read.
usage: features.py <group> <workers>
"""
import csv
import hashlib
import io
import json
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import subprocess

import pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
CODE = EXP / 'baselines/code/binary_function_similarity_rell'
SRC = Path('/artifact/rell/workspace/data/ida-features')
sys.path.insert(0, str(CODE))
from rell.merge_features import KINDS, usable  # noqa: E402

SPLITS = ('training', 'validation')
RELEVELS = ('O0', 'O3', 'MG', 'GMG', 'GO0', 'GO3', 'GOc')  # 2026-11-13: + the Ghidra-frontend tiers (data/ida-features-<V> = links into ida-features-ghidra)
_OLD_RELEVELS_NOTE = None  # MG (2026-11-10): MMAT_GENERATED .re. 2026-11-10: O0 .re / O3 .re groups (test pools only), from data/ida-features-<V>/<group>/


def src(group):
    v = group.split('_')[1]
    return Path(str(SRC) + f'-{v}') if v in RELEVELS else SRC


def re_fva_table(dataset, variant):
    # pool row -> fva in the O0/O3 .re (Cluster's CLAP export table, matched by re_name)
    t = pd.read_csv((lambda d: f'{d}/rows_{dataset}_{variant}.tsv')(next(d for d in (f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}_v2', f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}') if Path(d).exists())), sep='\t', dtype=str)
    al = Path(f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}_alias/rows_{dataset}_{variant}_alias.tsv')
    if al.exists(): t = pd.concat([t, pd.read_csv(al, sep='\t', dtype=str)])  # O3: functions merged by LLVM, kept as aliases (Cluster)
    return dict(zip(t.i.astype(int), t[f're_fva_{variant}']))


def wanted(group):
    dataset, variant = group.split('_')
    need = defaultdict(lambda: defaultdict(set))  # idb -> target -> {hex fva}
    if dataset == 'dataset1' and variant not in RELEVELS:
        for split in SPLITS:
            sel = json.loads((EXP / f'talos/{variant}/protocol/features/{split}/selected_{split}_Dataset-1.json').read_text())
            for idb, addrs in sel.items():
                need[idb][split] |= {hex(a) for a in addrs}
    keys = pd.read_parquet(EXP / f'pools/{dataset}/keys.parquet', columns=['row', 'idb_path', 'fva', 're_fva'])
    col = 'fva' if variant == 'original' else 're_fva'
    if variant in RELEVELS:
        m = re_fva_table(dataset, variant); col = 're_fva_lvl'; keys[col] = [m.get(int(r)) for r in keys.row]
    if variant in RELEVELS:
        keys = keys[keys[col].notna()]  # rows whose function is absent in the .re (Cluster missing.tsv): scored as misses
    assert keys[col].notna().all()
    for idb, ea in zip(keys.idb_path, keys[col]):
        need[idb]['test'].add(ea.lower())
    return dataset, variant, need


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def do_job(key, files, need, train_root, pool_root, hashes, catalog, counts, idbs):
    cfg = json.loads(files['config.json'])
    idb = cfg['idb_path']
    idbs.append(idb)
    if idb not in need:
        return None
    proof = json.loads(files['complete.json'])
    outs = {Path(p).name: h for p, h in proof['outputs'].items()}
    for name, data in files.items():
        if name in outs and hashlib.sha256(data).hexdigest() != outs[name]:
            raise ValueError(f'hash mismatch {key}/{name}')
    base = Path(idb).name.removesuffix('.i64')
    targets = need[idb]
    for kind in ('disasm', 'fss'):
        folder, suffix = KINDS[kind]
        src = [n for n in files if n.endswith(suffix)]
        assert len(src) == 1, (key, kind, src)
        raw = json.loads(files[src[0]])
        assert list(raw) == [idb]
        values = raw[idb]
        for target, addrs in targets.items():
            if kind == 'fss' and target != 'test':
                continue
            out = {'arch': values['arch']} if 'arch' in values else {}
            for a in sorted(addrs, key=lambda x: int(x, 16)):
                if not usable(values.get(a), kind):
                    raise ValueError(f'missing {kind} {idb}:{a} ({target})')
                out[a] = values[a]
            counts[f'{target}_{kind}'] += len(addrs)
            if target == 'test':
                write_json(pool_root / kind / f'{key}_{base}{suffix}', {idb: out})
            else:
                rel = f'{folder}_Dataset-1_{target}/{base}{suffix}'
                hashes[f'{target}\t{rel}'] = write_json(train_root / target / rel, {idb: out})
        del raw, values
    header = None
    if 'test' in targets:
        rows = list(csv.reader(io.StringIO(files['catalog1_128.csv'].decode())))
        header, body = rows[0], rows[1:]
        have = {r[1].lower(): r for r in body}
        for a in targets['test']:
            if a not in have:
                raise ValueError(f'missing catalog1 {idb}:{a}')
            catalog.append(have[a])
        counts['test_catalog1'] += len(targets['test'])
    return header


def do_shard(group, shard, need):
    dataset, variant = group.split('_')
    train_root = CODE / 'runs' / variant / 'features'
    pool_root = EXP / 'baselines/pool' / dataset / variant
    hashes, catalog, counts, idbs = {}, [], defaultdict(int), []
    header, cur, files = None, None, {}
    proc = subprocess.Popen(['zstd', '-dcq', str(src(group) / group / 'features' / shard)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode='r|') as t:
        for m in t:
            if not m.isfile():
                continue
            key, *rest = m.name.split('/')
            if key != cur:
                if cur is not None:
                    header = do_job(cur, files, need, train_root, pool_root, hashes, catalog, counts, idbs) or header
                cur, files = key, {}
            name = rest[-1]
            if name in ('complete.json', 'config.json') or (rest[0] == 'outputs' and (
                    name.endswith('_acfg_disasm.json') or name.endswith('_fss.json') or name == 'catalog1_128.csv')):
                files[name] = t.extractfile(m).read()
        if cur is not None:
            header = do_job(cur, files, need, train_root, pool_root, hashes, catalog, counts, idbs) or header
    if proc.wait() != 0:
        raise RuntimeError(f'zstd failed on {shard}')
    assert len(idbs) == len(set(idbs))
    return {'shard': shard, 'hashes': hashes, 'catalog': catalog, 'catalog_header': header,
            'counts': dict(counts), 'idbs': idbs}


def main(group, workers):
    dataset, variant, need = wanted(group)
    need = {k: dict(v) for k, v in need.items()}
    shards = sorted(p.name for p in (src(group) / group / 'features').glob('*.tar.zst'))
    results = []
    with ProcessPoolExecutor(workers) as pool:
        futs = {pool.submit(do_shard, group, s, need): s for s in shards}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(group, r['shard'], r['counts'], flush=True)
    seen = {i for r in results for i in r['idbs']}
    missing = sorted(set(need) - seen)
    if missing:
        raise ValueError(f'{len(missing)} needed binaries not in any shard, e.g. {missing[:3]}')
    total = defaultdict(int)
    for r in results:
        for k, v in r['counts'].items():
            total[k] += v
    if dataset == 'dataset1' and variant not in RELEVELS:
        for split in SPLITS:
            hashes = {r_: h for r in results for th, h in r['hashes'].items() for t, r_ in [th.split('\t')] if t == split}
            exp = sum(len(v.get(split, ())) for v in need.values())
            assert total[f'{split}_disasm'] == exp, (split, total[f'{split}_disasm'], exp)
            d = CODE / 'runs' / variant / 'features' / split
            (d / 'complete.json').write_text(json.dumps({
                'group': group, 'split': split, 'functions': exp, 'counts': {'disasm': {'required': exp}},
                'output_hashes': hashes, 'outputs': hashes,
                'source': str(SRC / group), 'selection': f'talos/{variant}/protocol'}, indent=1))
    pool_root = EXP / 'baselines/pool' / dataset / variant
    header = next(r['catalog_header'] for r in results if r['catalog_header'])
    with (pool_root / 'catalog.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in results:
            w.writerows(r['catalog'])
    exp = sum(len(v.get('test', ())) for v in need.values())
    assert total['test_disasm'] == total['test_fss'] == total['test_catalog1'] == exp, (dict(total), exp)
    (pool_root / 'complete.json').write_text(json.dumps({'group': group, 'counts': dict(total), 'binaries': len(need)}, indent=1))
    print('DONE', group, dict(total), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
