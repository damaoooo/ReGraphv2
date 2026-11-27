"""Paired Qwen text sets: native ASM (original binaries) vs Oc IR, on identical function identities.

Rows come from the ReLL Oc final sets (Dataset-1-Oc-fused/<split>_final_set). Kept rows:
  train / validation  rows whose (bin, function_name) has fresh IDA 9.4 disassembly in the original-binary author
                      selection (runs/fresh/original/protocol/<split>_Dataset-1.csv)  -> 98.8% / 98.9%
  test                the Talos-common rows (550,524; all covered); full_pool_index = row of the full Oc test pool
                      (= `row` in shared_candidates/keys_Oc_full_test_pool.parquet), used to score the shared lists
Texts:
  asm     basic blocks in address order, each block's bb_disasm instructions (IDA 9.4 + capstone), one per line,
          raw operands (no address/immediate normalization)
  oc_ir   the normalized Oc LLVM IR ReLL tokenizes (Dataset-1-Oc-rell, aligned row by row with Oc-fused)
The positive map is the Oc final set's map restricted to kept rows (anchors without a kept positive dropped).
Output: <out>/{asm,oc_ir}/{train,validation,test}_final_set/{train_dataset_pool, train_positive_map.pkl}, build.json
usage: build_qwen_sets.py <out_root> [--workers 12]
"""
import argparse
import json
import pickle
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset, load_from_disk

FUSED = Path('/artifact/rell/workspace/docs/Dataset-1-Oc-fused')
RELL = Path('/artifact/rell/workspace/docs/Dataset-1-Oc-rell')
ORIG = Path('/artifact/rell/baseline/binary_function_similarity_rell/runs/fresh/original')
SPLITS = {'train': 'training', 'validation': 'validation', 'test': 'testing'}


def asm_texts(job):
    """job = (json path, idb key, [(fva_int, row), ...]) -> [(row, text)]"""
    path, idb, wanted = job
    data = json.loads(Path(path).read_text())[idb]
    funcs = {int(k, 16) if isinstance(k, str) and k.startswith('0x') else int(k): v for k, v in data.items() if k != 'arch'}
    out = []
    for fva, row in wanted:
        blocks = funcs[fva]['basic_blocks']
        lines = []
        for _, b in sorted(blocks.items(), key=lambda kv: int(kv[0])):
            lines.extend(b['bb_disasm'])
        out.append((row, '\n'.join(lines)))
    return out


def build(split, out, workers):
    t0 = time.monotonic()
    fused = load_from_disk(str(FUSED / f'{split}_final_set/train_dataset_pool')).select_columns(['file_path', 'function_name', 'origin_binary_name']).to_pandas()
    fused['bin'] = fused.file_path.str.extract(rf'/functions/{split}/(.+)_functions/[^/]+$')[0]
    sel = pd.read_csv(ORIG / f'protocol/{SPLITS[split]}_Dataset-1.csv', usecols=['idb_path', 'fva', 'func_name'], dtype=str)
    sel['bin'] = sel.idb_path.str.removeprefix('IDBs/Dataset-1/').str.removesuffix('.i64')
    fva = sel.set_index(['bin', 'func_name']).fva
    fused['fva'] = fva.reindex(pd.MultiIndex.from_frame(fused[['bin', 'function_name']])).to_numpy()
    if split == 'test':
        keep = np.load(FUSED / 'test_talos_final_set/full_test_pool_indices.npy')
        assert fused.fva.iloc[keep].notna().all()
    else:
        keep = np.flatnonzero(fused.fva.notna().to_numpy())
    keep = np.sort(keep)
    # Oc IR text, aligned row by row with Oc-fused
    rell = load_from_disk(str(RELL / f'{split}_final_set/train_dataset_pool')).select_columns(['function_name', 'text'])
    sub = rell.select(keep)
    assert sub['function_name'] == fused.function_name.iloc[keep].tolist()
    oc_text = sub['text']
    # native ASM text from the per-binary disassembly JSONs
    jobs = defaultdict(list)
    for row in keep:
        r = fused.iloc[row]
        jobs[r.bin].append((int(r.fva, 16), int(row)))
    disasm = ORIG / f'features/{SPLITS[split]}/acfg_disasm_Dataset-1_{SPLITS[split]}'
    tasks = [(str(disasm / (b.split('/', 1)[1] + '_acfg_disasm.json')), f'IDBs/Dataset-1/{b}.i64', w) for b, w in jobs.items()]
    asm = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(asm_texts, tasks, chunksize=1):
            asm.update(res)
    asm_text = [asm[int(r)] for r in keep]
    # positive map restricted to kept rows, re-indexed
    pmap = pickle.load(open(FUSED / f'{split}_final_set/train_positive_map.pkl', 'rb'))
    new = {int(r): i for i, r in enumerate(keep)}
    restricted = {}
    for a, ps in pmap.items():
        if int(a) in new:
            q = [new[int(p)] for p in ps if int(p) in new]
            if q:
                restricted[new[int(a)]] = q
    meta = fused.iloc[keep]
    cols = {'function_name': meta.function_name.tolist(), 'bin': meta.bin.tolist(), 'origin_binary_name': meta.origin_binary_name.tolist(),
            'fva': meta.fva.tolist(), 'source_row': keep.astype(np.int64).tolist()}
    if split == 'test':
        cols['full_pool_index'] = keep.astype(np.int64).tolist()
    stats = {}
    for kind, texts in [('asm', asm_text), ('oc_ir', oc_text)]:
        d = out / kind / f'{split}_final_set'
        d.mkdir(parents=True, exist_ok=True)
        Dataset.from_dict(dict(cols, text=texts)).save_to_disk(str(d / 'train_dataset_pool'))
        pickle.dump(restricted, open(d / 'train_positive_map.pkl', 'wb'))
        lens = np.array([len(t) for t in texts])
        stats[kind] = {'median_chars': int(np.median(lens)), 'p90_chars': int(np.percentile(lens, 90)), 'empty': int((lens == 0).sum())}
    info = {'split': split, 'oc_rows': len(fused), 'kept_rows': len(keep), 'anchors_with_positive': len(restricted),
            'seconds': round(time.monotonic() - t0, 1), 'text_stats': stats}
    print(json.dumps(info), flush=True)
    return info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--splits', nargs='+', default=['validation', 'test', 'train'])
    a = p.parse_args()
    infos = [build(s, a.out, a.workers) for s in a.splits]
    (a.out / 'build.json').write_text(json.dumps({'script': str(Path(__file__).resolve()), 'splits': infos}, indent=2) + '\n')
