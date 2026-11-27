"""Qwen text pool 'goc_ir_canon' for coreutils: the Ghidra-frontend Oc IR, prepared like oc_ir_canon (Hex-Rays Oc IR).
Chain: Ghidra high .ll (data/ghidra/coreutils/high, lifter 96db0462) -> Oc .bc with Scripts/cluster/task2_bc.py (cluster copy,
local LLVM 18.1.3; the recompiled .re are byte-identical to the delivered G-Oc .re, 3518/3518) -> irsim_text.py (purify +
normalize_file, the text ReLL tokenizes; extraction with lift_state=None, see code/irsim_text.py) -> join to the pool on
(binary, fva) via the ghidra lift.json (name -> ea, status lifted) -> canon() (same function as oc_ir_canon).
Rows without Ghidra Oc IR (function rejected by the lifter, or purify failed) are written as 'MISSING'; their embeddings are
replaced by random vectors before scoring, as for the Ghidra .re tiers (they count as misses).
usage: build_goc_ir_set.py   -> exp/qwen_clap/pools/coreutils_goc_ir_canon
"""
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import Dataset

E = Path('/artifact/rell/workspace/exp')
G = E / 'ghidra_ir'
sys.path.insert(0, str(G / 'code'))
from irsim_text import canon  # noqa: E402

keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
assert (keys.row.to_numpy() == range(len(keys))).all()
recs = []
for tp in sorted((G / 'text/coreutils').glob('*.parquet')):
    b = tp.stem
    t = pd.read_parquet(tp, columns=['function_name', 'text', 'purify_ok'])
    lj = json.load(open(G / 'll/coreutils' / f'{b}.ll.lift.json'))
    ea = {}
    for f in lj['functions']:
        if f.get('status') == 'lifted':
            ea.setdefault(f['name'], []).append(int(f['ea'], 16))
    for n, x, ok in zip(t.function_name, t.text, t.purify_ok):
        e = ea.get(n, [])
        recs.append((f'coreutils/{b}', e[0] if len(e) == 1 else None, n, x if ok else None))
r = pd.DataFrame(recs, columns=['bin', 'fva_i', 'name_ir', 'text'])
info = {'ir_functions': len(r), 'ir_no_fva': int(r.fva_i.isna().sum()), 'ir_null_text': int(r.text.isna().sum())}
r = r.dropna(subset=['fva_i']).astype({'fva_i': int})
assert not r.duplicated(['bin', 'fva_i']).any(), 'duplicate (bin, fva) in the Ghidra IR'
k = keys.assign(fva_i=keys.fva.map(lambda x: int(x, 16)))
m = k.merge(r, on=['bin', 'fva_i'], how='left').sort_values('row')
assert len(m) == len(keys)
have = m.text.notna()
info['name_mismatch'] = int((have & (m.function_name != m.name_ir)).sum())
assert info['name_mismatch'] == 0, info
missing = m.row[~have].astype(int).tolist()
goc = json.load(open(E / 'qwen_clap/pools/coreutils_goc_re_asm_norm/build.json'))['rows_without_function']
info.update(rows=len(keys), rows_without_ir=missing, n_rows_without_ir=len(missing),
            same_missing_as_goc_re=sorted(missing) == sorted(goc), n_missing_goc_re=len(goc),
            only_ir_missing=sorted(set(missing) - set(goc))[:50], only_re_missing=sorted(set(goc) - set(missing))[:50])
raw = [x if isinstance(x, str) else None for x in m.text]
texts = [canon(x) if x else 'MISSING' for x in raw]
info['texts_changed_by_canon'] = sum(a is not None and a != b for a, b in zip(raw, texts))
dst = E / 'qwen_clap/pools/coreutils_goc_ir_canon'
Dataset.from_dict({'full_pool_index': keys.row.tolist(), 'bin': keys.bin.tolist(),
                   'function_name': keys.function_name.tolist(), 'text': texts}).save_to_disk(str(dst))
lens = pd.Series([len(t) for t in texts])
info.update(source='Ghidra high .ll -> Oc (task2_bc) -> irsim_text -> (bin, fva) join -> canon', median_chars=float(lens.median()),
            p90_chars=float(lens.quantile(.9)), rows_without_function=missing)
(dst / 'build.json').write_text(json.dumps(info, indent=2) + '\n')
print(json.dumps({k: v for k, v in info.items() if k not in ('rows_without_ir', 'rows_without_function')}, indent=1))
print('example row 0:\n' + texts[0][:600])
