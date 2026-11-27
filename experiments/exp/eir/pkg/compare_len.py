"""EIR pilot: token-length comparison of the same functions as EIR (rev.ng isolate, no optimization), Hex-Rays IR O0 and
Oc. All lengths use the ReLL BPE tokenizer on the same normalized text (purify + normalize_file), untruncated.
Dataset-1: the 5 ncat pool sets (O0 untruncated text is not on the workstation, so O0 there is the 2048-capped input_ids
length and is reported only as 'share at the cap'). coreutils: every rev.ng function matched by (binary, fva) to the
untruncated coreutils-{O0,Oc}-rell text (not only pool functions)."""
import glob, os, sys
import numpy as np, pandas as pd
from datasets import load_from_disk
from tokenizers import Tokenizer
import pyarrow.parquet as pq

P = '/artifact/rell/workspace/exp/eir/pilot'
TOK = Tokenizer.from_file('/artifact/rell/Tokenizer/output_tokenizer/llvm_ir_bpe.json')
ntok = lambda s: len(TOK.encode(s).ids)


def summ(name, a):
    a = np.asarray(a, float)
    return (f'{name:<10} n={len(a):5d} median={np.median(a):8.0f} mean={a.mean():9.0f} p90={np.percentile(a, 90):9.0f} '
            f'>2048: {np.mean(a > 2048) * 100:5.1f}%')


# Dataset-1 ncat
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{P}/*_ncat.parquet'))], ignore_index=True)
d = d[d.ok.fillna(False).astype(bool)]
oc = load_from_disk('/artifact/rell/workspace/data/Dataset-1-Oc-rell/test_final_set/train_dataset_pool')
o0 = load_from_disk('/artifact/rell/workspace/data/Dataset-1-O0-fused/test_final_set/train_dataset_pool')
d['oc_tok'] = [ntok(oc[int(r)]['text']) for r in d.rell_row_Oc]
d['o0_cap'] = [len(o0[int(r)]['input_ids']) for r in d.rell_row_O0]
print('Dataset-1, ncat (5 archs, pool functions)')
print(summ('EIR', d.ntok)); print(summ('Oc', d.oc_tok))
print(f'O0 (capped input_ids) at the 2048 cap: {np.mean(d.o0_cap >= 2048) * 100:.1f}%')
print(f'EIR / Oc token ratio: median {np.median(d.ntok / d.oc_tok):.1f}x')

# coreutils
rows = []
for f in sorted(glob.glob(f'{P}/cu_*.isolate.tar')):
    n = os.path.basename(f)[:-len('.isolate.tar')]
    pq_path = f'{P}/{n}.parquet'
    if os.path.exists(pq_path):
        rows.append(n)
print('\ncoreutils pool functions matched:', sum(len(pd.read_parquet(f'{P}/{n}.parquet')) for n in rows))
