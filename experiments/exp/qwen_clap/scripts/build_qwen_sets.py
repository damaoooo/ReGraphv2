"""S7: Qwen text pools for the two test pools, row-aligned with pools/<dataset>/keys.parquet (row = pool row).

  asm_norm     original binary, basic blocks in address order, Talos bb_norm per instruction printed like assembly
               ('mov_fp,_sp' -> 'mov fp, sp'), exactly as qwen_eval/build_asm_norm.py / coreutils/build_cu_sets.py did.
               Source: the S5 pool extraction baselines/pool/<dataset>/original/disasm/*_acfg_disasm.json (Cluster S2
               IDA features, Lumina off), function = (idb_path, fva).
  oc_re_asm_norm  same printing on the Oc .re: baselines/pool/<dataset>/Oc/disasm, function = (idb_path, re_fva)
               (as eir/ablation/eir_qwen_sets.py oc_re_asm_norm, now for the whole pool; added 2026-11-07).
  oc_ir_canon  Oc IR text (untruncated, the text ReLL tokenizes) with local names renumbered by canon() from
               irsim_text.py (same function as 11-02 oc_ir_canon; source sha of canon e092036c...).
               Dataset-1: Dataset-1-Oc-rell/test_final_set row = keys.rell_row_Oc (rell is row-aligned with fused).
               coreutils: coreutils-Oc-rell parquet joined on (binary_name, fva) = (keys.bin, keys.fva); the joined
               row's function_name must equal keys.function_name.
Output: qwen_clap/pools/<dataset>_<kind>/ (HF dataset: full_pool_index, bin, function_name, text) + build.json
usage: build_qwen_sets.py <dataset1|coreutils> <asm_norm|oc_ir_canon> [--workers 8]
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from datasets import Dataset, load_from_disk

E = Path('/artifact/rell/workspace/exp')
DATA = Path('/artifact/rell/workspace/data')
sys.path.insert(0, '/home/user/HermesSim-from-cluster-irsim/code')
sys.path.insert(0, '/home/user/coreutils-irsim/code')  # 2026-11-10: the HermesSim-from-cluster-irsim checkout is gone; canon is only used by oc_ir_canon
from irsim_text import canon  # noqa: E402


def pretty(n):
    return n.replace(',_', ', ').replace('_', ' ', 1)


def asm_job(job):
    path, wanted = job
    d = json.loads(Path(path).read_text())
    idb = next(iter(d))
    out = []
    for fva, row in wanted:
        bbs = d[idb][fva]['basic_blocks']
        out.append((row, '\n'.join(pretty(n) for k in sorted(bbs, key=int) for n in bbs[k]['bb_norm'])))
    return idb, out


def asm_norm(ds, keys, workers, variant='original'):
    by_idb = defaultdict(list)
    fvas = keys.fva if variant == 'original' else keys.re_fva.str.lower()
    if variant in ('O0', 'O3', 'MG', 'GMG', 'GO0', 'GO3', 'GOc'):  # + Ghidra tiers (2026-11-13)  # MG = MMAT_GENERATED .re. 2026-11-10: O0 .re / O3 .re, row -> fva from Cluster's per-row tables (O3 incl. LLVM-merged aliases)
        t = pd.read_csv((lambda d: d / f'rows_{ds}_{variant}.tsv')(DATA / f'clap-export-{variant}/{ds}_{variant}_v2' if (DATA / f'clap-export-{variant}/{ds}_{variant}_v2').exists() else DATA / f'clap-export-{variant}/{ds}_{variant}'), sep='\t', dtype=str)
        al = DATA / f'clap-export-{variant}/{ds}_{variant}_alias/rows_{ds}_{variant}_alias.tsv'
        if al.exists(): t = pd.concat([t, pd.read_csv(al, sep='\t', dtype=str)])
        m = dict(zip(t.i.astype(int), t[f're_fva_{variant}'].str.lower())); fvas = [m.get(int(r)) for r in keys.row]
    for row, idb, fva in zip(keys.row, keys.idb_path, fvas):
        if fva is not None: by_idb[idb].append((fva, row))
    files = glob.glob(str(E / f'baselines/pool/{ds}/{variant}/disasm/*_acfg_disasm.json'))
    out = [None] * len(keys)
    seen = set()
    with ProcessPoolExecutor(workers) as ex:
        futs = []
        for path in files:
            with open(path) as f:  # the first JSON key is the idb path; read it from the head of the file
                idb = f.read(4096).split('"')[1]
            if idb in by_idb:
                futs.append(ex.submit(asm_job, (path, by_idb[idb])))
        for fu in futs:
            idb, res = fu.result()
            seen.add(idb)
            for row, t in res:
                out[row] = t
    missing = [r for r, t in enumerate(out) if t is None]
    nofunc = [int(r) for r, f in zip(keys.row, fvas) if f is None]
    assert sorted(missing) == sorted(nofunc), f'{len(missing)} pool rows without asm (e.g. {missing[:5]})'
    for r in missing: out[r] = 'MISSING'  # no function in the .re: the embedding is replaced by a random vector before scoring
    return out, {'disasm_files': len(files), 'binaries_used': len(seen), 'rows_without_function': missing}


def oc_ir_canon(ds, keys, workers):
    if ds == 'dataset1':
        rell = load_from_disk(str(DATA / 'Dataset-1-Oc-rell/test_final_set/train_dataset_pool'))
        sub = rell.select(keys.rell_row_Oc.tolist())
        names, bins, raw = sub['function_name'], sub['binary_name'], sub['text']
        bad = sum(n != k for n, k in zip(names, keys.function_name))
        badb = sum(b.removeprefix('test/') != k for b, k in zip(bins, keys.bin))  # rell binary_name has a 'test/' prefix
        info = {'source': 'Dataset-1-Oc-rell/test_final_set rows keys.rell_row_Oc', 'name_mismatch': bad, 'bin_mismatch': badb}
    else:
        parts = sorted(glob.glob(str(DATA / 'coreutils-Oc-rell/data/*.parquet')))
        rell = pd.concat([pd.read_parquet(p, columns=['binary_name', 'function_name', 'fva', 'text']) for p in parts])
        rell['fva_i'] = rell.fva.map(lambda x: int(x, 16) if isinstance(x, str) else -1)
        k = keys.assign(fva_i=keys.fva.map(lambda x: int(x, 16)))
        m = k.merge(rell, left_on=['bin', 'fva_i'], right_on=['binary_name', 'fva_i'], how='left', suffixes=('', '_r'))
        assert len(m) == len(keys), 'duplicate (binary_name, fva) in coreutils rell'
        m = m.sort_values('row')
        assert m.text.notna().all(), f'{m.text.isna().sum()} pool rows without Oc IR'
        bad = int((m.function_name != m.function_name_r).sum())
        raw = m.text.tolist()
        info = {'source': 'coreutils-Oc-rell joined on (binary_name, fva)', 'name_mismatch': bad, 'rell_parts': len(parts)}
    assert info['name_mismatch'] == 0, info
    with ProcessPoolExecutor(workers) as ex:
        out = list(ex.map(canon, raw, chunksize=2000))
    info['texts_changed_by_canon'] = sum(a != b for a, b in zip(raw, out))
    return out, info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['dataset1', 'coreutils'])
    p.add_argument('kind', choices=['asm_norm', 'oc_ir_canon', 'oc_re_asm_norm', 'o0_re_asm_norm', 'o3_re_asm_norm', 'mg_re_asm_norm',
                                         'gmg_re_asm_norm', 'go0_re_asm_norm', 'go3_re_asm_norm', 'goc_re_asm_norm'])
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    keys = pd.read_parquet(E / f'pools/{a.dataset}/keys.parquet')
    assert (keys.row.to_numpy() == range(len(keys))).all()
    if a.kind == 'oc_re_asm_norm':
        texts, info = asm_norm(a.dataset, keys, a.workers, variant='Oc')
    elif a.kind in ('o0_re_asm_norm', 'o3_re_asm_norm', 'mg_re_asm_norm'):
        texts, info = asm_norm(a.dataset, keys, a.workers, variant=a.kind[:2].upper())
    elif a.kind in ('gmg_re_asm_norm', 'go0_re_asm_norm', 'go3_re_asm_norm', 'goc_re_asm_norm'):  # Ghidra tiers
        texts, info = asm_norm(a.dataset, keys, a.workers, variant={'gmg': 'GMG', 'go0': 'GO0', 'go3': 'GO3', 'goc': 'GOc'}[a.kind.split('_')[0]])
    else:
        texts, info = (asm_norm if a.kind == 'asm_norm' else oc_ir_canon)(a.dataset, keys, a.workers)
    assert all(isinstance(t, str) and t for t in texts), 'empty text'
    dst = E / f'qwen_clap/pools/{a.dataset}_{a.kind}'
    ds = Dataset.from_dict({'full_pool_index': keys.row.tolist(), 'bin': keys.bin.tolist(),
                            'function_name': keys.function_name.tolist(), 'text': texts})
    ds.save_to_disk(str(dst))
    lens = pd.Series([len(t) for t in texts])
    info.update(rows=len(ds), median_chars=float(lens.median()), p90_chars=float(lens.quantile(.9)))
    (dst / 'build.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info))
    print('example row 0:\n' + texts[0][:400])
