"""S11 truncation shares on the ablation rows (pools/coreutils/pool_rows_eir.npy, 37,130): share of functions whose
Qwen3 input (instruction + text, tokenized by embed_qwen.py) reaches max_length 2048, i.e. is truncated. Read from each
embedding's n_tokens.npy / rows.npy and its pool's full_pool_index (same definition as meta.json truncated_share, which
is over the whole pool). Writes eir/ablation/trunc_share.{md,json}.
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_from_disk

E = Path('/artifact/rell/workspace/exp')
A = E / 'eir/ablation/emb'
Q = E / 'qwen_clap/emb'
EMB = {'asm original': Q / 'coreutils_asm_norm_06b', 'asm EIR .re': A / 'qwen_eir_re_asm_norm_06b',
       'asm Oc .re': A / 'qwen_oc_re_asm_norm_06b', 'IR EIR text': A / 'qwen_eir_ir_canon_06b',
       'IR O0': A / 'qwen_o0_ir_canon_06b', 'IR Oc': Q / 'coreutils_oc_ir_canon_06b'}
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
res = {}
for lab, d in EMB.items():
    if not (d / 'n_tokens.npy').exists():
        res[lab] = None; continue
    meta = json.loads((d / 'meta.json').read_text())
    assert meta['shards'] == 1 and meta['positions'] is None
    fpi = np.asarray(load_from_disk(meta['pool'])['full_pool_index'])
    ntok = np.full(meta.get('full_size') or (fpi.max() + 1), -1, dtype=np.int64)
    ntok[fpi[np.load(d / 'rows.npy')]] = np.load(d / 'n_tokens.npy')
    t = ntok[abl]
    assert (t > 0).all(), lab
    res[lab] = {'n': int(len(t)), 'truncated': int((t >= meta['max_length']).sum()),
                'share': float((t >= meta['max_length']).mean()), 'median_tokens': float(np.median(t))}
lines = [f'Qwen3 input truncation (>= 2048 tokens incl. instruction) on the {len(abl)} ablation rows', '',
         '| input | truncated | share | median tokens |', '|---|---|---|---|']
for lab, r in res.items():
    lines.append(f'| {lab} | ' + ('pending | | |' if r is None else f"{r['truncated']} | {r['share'] * 100:.1f}% | {r['median_tokens']:.0f} |"))
W = E / 'eir/ablation'
(W / 'trunc_share.md').write_text('\n'.join(lines) + '\n'); (W / 'trunc_share.json').write_text(json.dumps(res, indent=1))
print('\n'.join(lines))
