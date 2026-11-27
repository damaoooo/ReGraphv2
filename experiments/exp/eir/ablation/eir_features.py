"""S11-A: pull the baseline inputs for the EIR .re out of the packed eir-re IDA features (same layout as ida-features).

Pool rows: coreutils r2 pool, not mips64 (rev.ng has no MIPS64). The EIR .re keeps the original logical idb_path; its
functions carry the IDA names of the original (Cluster renamed local_<addr> back), so each pool row is found by
(idb_path, function_name) in the job's functions.json. Writes, in the S5 layout (baselines/scripts/features.py):
  baselines/pool/coreutils/EIR/{disasm,fss}/<key>_<base><suffix>   {idb: {arch, <eir fva>: ...}}
  baselines/pool/coreutils/EIR/catalog.csv                          catalog1_128 rows of the found functions
  baselines/pool/coreutils/EIR/eir_rows.parquet                     row, idb_path, function_name, eir_fva, status
Unlike features.py a missing function is NOT an error: it is recorded (status) and the ablation pool drops it.
usage: eir_features.py <workers>
"""
import csv, hashlib, io, json, subprocess, sys, tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd

EXP = Path('/artifact/rell/workspace/exp')
CODE = EXP / 'baselines/code/binary_function_similarity_rell'
SRC = Path('/artifact/rell/workspace/data/eir-re/ida-features/coreutils_EIR/features')
OUT = EXP / 'baselines/pool/coreutils/EIR'
sys.path.insert(0, str(CODE))
from rell.merge_features import KINDS, usable  # noqa: E402

keys = pd.read_parquet(EXP / 'pools/coreutils/keys.parquet')
pool = np.load(EXP / 'lists/cpu_seed42/coreutils/pool_rows.npy')
P = keys.iloc[pool]
P = P[P.arch != 'mips64'][['row', 'idb_path', 'function_name']]
NEED = defaultdict(dict)  # idb -> function_name -> row
for r, idb, fn in P.itertuples(index=False):
    NEED[idb][fn] = int(r)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(obj).encode())


def do_job(key, files, out_rows, catalog):
    cfg = json.loads(files['config.json'])
    idb = cfg['idb_path']
    if idb not in NEED:
        return None
    proof = json.loads(files['complete.json'])
    outs = {Path(p).name: h for p, h in proof['outputs'].items()}
    for name, data in files.items():
        if name in outs and hashlib.sha256(data).hexdigest() != outs[name]:
            raise ValueError(f'hash mismatch {key}/{name}')
    funcs = json.loads(files['functions.json'])
    byname = defaultdict(list)
    for f in funcs:
        byname[f['name']].append(f['fva'].lower())
    want = NEED[idb]
    found = {}
    for fn, row in want.items():
        c = byname.get(fn, [])
        if len(c) == 1:
            found[c[0]] = (fn, row)
        else:
            out_rows.append((row, idb, fn, None, 'name_missing' if not c else 'name_ambiguous'))
    base = Path(idb).name.removesuffix('.i64')
    bad = set()
    for kind in ('disasm', 'fss'):
        folder, suffix = KINDS[kind]
        src = [n for n in files if n.endswith(suffix)]
        assert len(src) == 1, (key, kind, src)
        values = json.loads(files[src[0]])[idb]
        out = {'arch': values['arch']} if 'arch' in values else {}
        for a in found:
            if usable(values.get(a), kind):
                out[a] = values[a]
            else:
                bad.add((a, kind))
        write_json(OUT / kind / f'{key}_{base}{suffix}', {idb: out})
    rows = list(csv.reader(io.StringIO(files['catalog1_128.csv'].decode())))
    header, body = rows[0], rows[1:]
    have = {r[1].lower(): r for r in body}
    for a, (fn, row) in found.items():
        if a in have:
            catalog.append(have[a])
        else:
            bad.add((a, 'catalog1'))
        miss = sorted(k for (aa, k) in bad if aa == a)
        out_rows.append((row, idb, fn, a, 'ok' if not miss else 'missing_' + '+'.join(miss)))
    return header


def do_shard(shard):
    out_rows, catalog, header, cur, files = [], [], None, None, {}
    proc = subprocess.Popen(['zstd', '-dcq', str(SRC / shard)], stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout, mode='r|') as t:
        for m in t:
            if not m.isfile():
                continue
            key, *rest = m.name.split('/')
            if key != cur:
                if cur is not None:
                    header = do_job(cur, files, out_rows, catalog) or header
                cur, files = key, {}
            name = rest[-1]
            if name in ('complete.json', 'config.json') or (rest[0] == 'outputs' and (
                    name.endswith('_acfg_disasm.json') or name.endswith('_fss.json') or name in ('catalog1_128.csv', 'functions.json'))):
                files[name] = t.extractfile(m).read()
        if cur is not None:
            header = do_job(cur, files, out_rows, catalog) or header
    if proc.wait() != 0:
        raise RuntimeError(f'zstd failed on {shard}')
    return out_rows, catalog, header


if __name__ == '__main__':
    workers = int(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    rows, catalog, header = [], [], None
    shards = sorted(p.name for p in SRC.glob('*.tar.zst'))
    with ProcessPoolExecutor(workers) as ex:
        for f in as_completed([ex.submit(do_shard, s) for s in shards]):
            r, c, h = f.result()
            rows += r; catalog += c; header = header or h
    df = pd.DataFrame(rows, columns=['row', 'idb_path', 'function_name', 'eir_fva', 'status'])
    seen = set(df.row)
    lost = [(r, i, fn, None, 'binary_missing') for i, d in NEED.items() for fn, r in d.items() if r not in seen]
    df = pd.concat([df, pd.DataFrame(lost, columns=df.columns)], ignore_index=True).sort_values('row')
    assert len(df) == len(P) and df.row.is_unique
    df.to_parquet(OUT / 'eir_rows.parquet')
    with open(OUT / 'catalog.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(catalog)
    print(len(df), dict(Counter(df.status)))
