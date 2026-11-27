"""S11 B v2: ReLL length shares of the de-tagged EIR body-first set on the ablation rows (37,130), from Cluster's
token_lens.parquet (untruncated ReLL BPE token count of the whole text and of the leading body, bos/eos included):
share over 2,048 (whole text) and share whose body fits in 2,048. Mapping keys.rell_row_O0 -> token_lens.o0_row.
Updates trunc_share_rell.json['EIR bodyfirst noisa'] and writes body_fit_noisa.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

E = Path('/artifact/rell/workspace/exp')
A = E / 'eir/ablation'
src = Path('/artifact/rell/workspace/data/eir/Coreutils-EIR-bodyfirst-noisa-fused')
keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
tl = pd.read_parquet(src / 'token_lens.parquet').set_index('o0_row')
t = tl.loc[keys.rell_row_O0.to_numpy()[abl].astype(int)]
assert len(t) == len(abl) and t.token_len.notna().all()
w, b = t.token_len.to_numpy(), t.body_token_len.to_numpy()
tr = json.loads((A / 'trunc_share_rell.json').read_text())
tr['EIR bodyfirst noisa'] = {'n': int(len(w)), 'over_2048': int((w > 2048).sum()), 'share': float((w > 2048).mean()),
                             'median_tokens': float(np.median(w))}
(A / 'trunc_share_rell.json').write_text(json.dumps(tr, indent=1))
bf = {'rows': int(len(b)), 'body_fits_2048': int((b <= 2048).sum()), 'share': float((b <= 2048).mean()),
      'body_median_tokens': float(np.median(b)), 'source': str(src / 'token_lens.parquet')}
(A / 'body_fit_noisa.json').write_text(json.dumps(bf, indent=1))
print(tr['EIR bodyfirst noisa'], bf)
