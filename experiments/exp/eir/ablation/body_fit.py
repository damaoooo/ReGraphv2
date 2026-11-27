"""S11 B: on the ablation rows, share of EIR body-first texts whose lifted function body alone fits in ReLL's 2,048 tokens.
Body = text_b_bodyfirst up to the first '\n}\n' (the end of the leading define). Tokens counted with the ReLL tokenizer
(rell/models/O0/tokenizer.json = llvm_ir_bpe.json) plus bos/eos, like the rell token_len columns. The whole-text count
(token_len_b_bodyfirst) is also checked against this tokenizer on the same rows. Writes eir/ablation/body_fit.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

E = Path('/artifact/rell/workspace/exp')
R = Path('/artifact/rell/workspace/data/eir/coreutils-EIR-rell')
keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
omap = pd.read_parquet(R / 'o0_row_map.parquet')
o2r = dict(zip(omap.o0_row.to_numpy(), omap.rell_row.to_numpy()))
rr = np.array([o2r[int(x)] for x in keys.rell_row_O0.to_numpy()[abl]])
eir = pd.concat([pd.read_parquet(p, columns=['text_b_bodyfirst', 'token_len_b_bodyfirst']) for p in sorted((R / 'data').glob('*.parquet'))],
                ignore_index=True).iloc[rr]
tok = Tokenizer.from_file('/artifact/rell/workspace/exp/rell/models/O0/tokenizer.json')
texts = eir.text_b_bodyfirst.tolist()
cut = [t.find('\n}\n') for t in texts]
assert all(c > 0 for c in cut)
body = [t[:c + 2] for t, c in zip(texts, cut)]
nb = np.array([len(e.ids) for e in tok.encode_batch(body, add_special_tokens=False)]) + 2
chk = np.random.default_rng(0).choice(len(texts), 300, replace=False)
nw = np.array([len(e.ids) for e in tok.encode_batch([texts[i] for i in chk], add_special_tokens=False)]) + 2
res = {'rows': len(texts), 'body_fits_2048': int((nb <= 2048).sum()), 'share': float((nb <= 2048).mean()),
       'body_median_tokens': float(np.median(nb)),
       'whole_text_check_300_rows_equal': int((nw == eir.token_len_b_bodyfirst.to_numpy()[chk]).sum())}
(E / 'eir/ablation/body_fit.json').write_text(json.dumps(res, indent=1))
print(res)
