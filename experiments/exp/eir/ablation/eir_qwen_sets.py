"""S11: Qwen text pools for the coreutils ablation, row-aligned with pools/coreutils/keys.parquet (row = pool row).
Rows outside the ablation pool (pool_rows_eir.npy) get the placeholder '.' and are never scored.

  oc_re_asm_norm   Oc .re, Talos bb_norm per instruction (same printing as build_r2_qwen_sets.asm_norm), from the S5 pool
                   extraction baselines/pool/coreutils/Oc/disasm (function = (idb_path, re_fva)).
  eir_re_asm_norm  EIR .re, same, from baselines/pool/coreutils/EIR/disasm (function = (idb_path, eir_fva)).
  eir_ir_canon     EIR text_main (eir/coreutils-EIR-rell, rule v1.20) via keys.rell_row_O0 -> o0_row_map ->
                   rell_row, local names renumbered by canon() (same function as oc_ir_canon).
  o0_ir_canon      Hex-Rays O0 IR (coreutils-O0-rell joined on (binary_name, fva)), canon() as above.
Original asm_norm and Oc IR canon already exist (qwen_clap/pools/coreutils_{asm_norm,oc_ir_canon}).
Output: eir/ablation/qwen_pools/coreutils_<kind>/ (HF dataset: full_pool_index, bin, function_name, text) + build.json
usage: eir_qwen_sets.py <kind> [--workers 8]
"""
import argparse, glob, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from datasets import Dataset

E = Path('/artifact/rell/workspace/exp'); DATA = Path('/artifact/rell/workspace/data')
sys.path.insert(0, '/home/user/HermesSim-from-cluster-irsim/code')
from irsim_text import canon  # noqa: E402
sys.path.insert(0, str(E / 'qwen_clap/scripts'))
from build_r2_qwen_sets import asm_job  # noqa: E402  (same bb_norm printing)

keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
K = keys.iloc[abl]


def asm_from(variant, col_map):
    by_idb = defaultdict(list)
    for row, idb in zip(K.row, K.idb_path):
        by_idb[idb].append((col_map[row], row))
    files = glob.glob(str(E / f'baselines/pool/coreutils/{variant}/disasm/*_acfg_disasm.json'))
    out = {}
    with ProcessPoolExecutor(a.workers) as ex:
        futs = []
        for path in files:
            with open(path) as f:
                idb = f.read(4096).split('"')[1]
            if idb in by_idb:
                futs.append(ex.submit(asm_job, (path, by_idb[idb])))
        for fu in futs:
            out.update(dict(fu.result()[1]))
    return out, {'disasm_files': len(files)}


def ir_canon(raw_by_row):
    rows = list(raw_by_row)
    with ProcessPoolExecutor(a.workers) as ex:
        txt = list(ex.map(canon, [raw_by_row[r] for r in rows], chunksize=1000))
    return dict(zip(rows, txt))


p = argparse.ArgumentParser(); p.add_argument('kind'); p.add_argument('--workers', type=int, default=8); a = p.parse_args()
if a.kind == 'oc_re_asm_norm':
    got, info = asm_from('Oc', dict(zip(keys.row, keys.re_fva.str.lower())))
elif a.kind == 'eir_re_asm_norm':
    er = pd.read_parquet(E / 'baselines/pool/coreutils/EIR/eir_rows.parquet')
    got, info = asm_from('EIR', dict(zip(er.row, er.eir_fva)))
elif a.kind == 'eir_ir_canon':
    m = pd.read_parquet(DATA / 'eir/coreutils-EIR-rell/o0_row_map.parquet')
    o2r = dict(zip(m.o0_row.astype(int), m.rell_row.astype(int)))
    parts = sorted(glob.glob(str(DATA / 'eir/coreutils-EIR-rell/data/*.parquet')))
    rell = pd.concat([pd.read_parquet(x, columns=['ida_name', 'text_main']) for x in parts], ignore_index=True)
    want = {int(r): o2r[int(o)] for r, o in zip(K.row, K.rell_row_O0)}
    names = rell.ida_name.to_numpy()
    bad = sum(names[want[r]] != fn for r, fn in zip(K.row, K.function_name))
    got = ir_canon({r: rell.text_main.iat[want[r]] for r in want})
    info = {'source': 'coreutils-EIR-rell text_main via rell_row_O0 -> o0_row_map', 'name_mismatch': int(bad)}
elif a.kind == 'o0_ir_canon':
    parts = sorted(glob.glob(str(DATA / 'coreutils-O0-rell/data/*.parquet')))
    rell = pd.concat([pd.read_parquet(x, columns=['binary_name', 'function_name', 'fva', 'text']) for x in parts])
    rell['fva_i'] = rell.fva.map(lambda x: int(x, 16) if isinstance(x, str) else -1)
    k = K.assign(fva_i=K.fva.map(lambda x: int(x, 16)))
    mm = k.merge(rell, left_on=['bin', 'fva_i'], right_on=['binary_name', 'fva_i'], how='left', suffixes=('', '_r'))
    assert len(mm) == len(K) and mm.text.notna().all()
    info = {'source': 'coreutils-O0-rell joined on (binary_name, fva)', 'name_mismatch': int((mm.function_name != mm.function_name_r).sum())}
    got = ir_canon(dict(zip(mm.row.astype(int), mm.text)))
else:
    sys.exit(__doc__)
missing = [int(r) for r in K.row if not got.get(int(r))]
assert not missing, f'{len(missing)} ablation rows without text, e.g. {missing[:5]}'
assert info.get('name_mismatch', 0) == 0, info
texts = ['.'] * len(keys)
for r, t in got.items():
    texts[int(r)] = t
dst = E / f'eir/ablation/qwen_pools/coreutils_{a.kind}'
Dataset.from_dict({'full_pool_index': keys.row.tolist(), 'bin': keys.bin.tolist(), 'function_name': keys.function_name.tolist(),
                   'text': texts}).save_to_disk(str(dst))
lens = pd.Series([len(got[int(r)]) for r in K.row])
info.update(ablation_rows=len(K), median_chars=float(lens.median()), p90_chars=float(lens.quantile(.9)))
(dst / 'build.json').write_text(json.dumps(info, indent=2) + '\n')
print(a.kind, json.dumps(info))
