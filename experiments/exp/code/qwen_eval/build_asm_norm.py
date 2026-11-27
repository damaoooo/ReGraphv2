"""Normalized native-asm text for the fairness control (asm without absolute addresses), test split only.

Rows: exactly the rows of qwen_native_vs_oc/asm/test_final_set (550,524 Talos-common functions, same order and
full_pool_index). Text: the same basic blocks in address order, but each instruction from Talos' bb_norm (the
Marcelli et al. normalization used by the asm baselines: branch/call targets and large immediates -> himm, memory
operands simplified) instead of the raw capstone bb_disasm. bb_norm writes 'mov_fp,_sp'; it is printed back as
'mov fp, sp' (first '_' and ',_' only), so the text reads like assembly.
Output: qwen_native_vs_oc/asm_norm/test_final_set/{train_dataset_pool, train_positive_map.pkl}
"""
import glob
import json
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from datasets import load_from_disk

Q = Path('/artifact/rell/workspace/docs/qwen_native_vs_oc')
FEAT = '/artifact/rell/baseline/binary_function_similarity_rell/runs/fresh/original/features/testing/acfg_disasm_Dataset-1_testing'


def pretty(n):
    return n.replace(',_', ', ').replace('_', ' ', 1)


def texts(job):
    path, wanted = job
    d = json.loads(Path(path).read_text())
    idb = next(iter(d))
    out = []
    for fva, row in wanted:
        bbs = d[idb][fva]['basic_blocks']
        out.append((row, '\n'.join(pretty(n) for k in sorted(bbs, key=int) for n in bbs[k]['bb_norm'])))
    return out


if __name__ == '__main__':
    asm = load_from_disk(str(Q / 'asm/test_final_set/train_dataset_pool'))
    by_bin = defaultdict(list)
    for row, (b, f) in enumerate(zip(asm['bin'], asm['fva'])):
        by_bin[b].append((f, row))
    jobs = []
    for path in glob.glob(f'{FEAT}/*.json'):
        b = Path(path).name[:-len('_acfg_disasm.json')]
        proj_b = next((k for k in by_bin if k.endswith('/' + b)), None)
        if proj_b:
            jobs.append((path, by_bin[proj_b]))
    assert sum(len(w) for _, w in jobs) == len(asm), 'every row must be covered'
    out = [None] * len(asm)
    with ProcessPoolExecutor(16) as ex:
        for res in ex.map(texts, jobs, chunksize=1):
            for row, t in res:
                out[row] = t
    assert all(t is not None for t in out)
    ds = asm.remove_columns('text').add_column('text', out)
    dst = Q / 'asm_norm/test_final_set'
    dst.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(dst / 'train_dataset_pool'))
    shutil.copy2(Q / 'asm/test_final_set/train_positive_map.pkl', dst / 'train_positive_map.pkl')
    print('written', dst, len(ds))
    print('example raw:\n' + asm[3]['text'][:300] + '\nexample norm:\n' + out[3][:300])
