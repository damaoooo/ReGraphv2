"""S12 Qwen text pools (HF dataset: full_pool_index = vuln row, bin, function_name, text) with the builders:
  asm_norm_original / asm_norm_Oc  Talos bb_norm per instruction printed like assembly (build_r2_qwen_sets.asm_job),
                                   from feat/<arm>/disasm (original fva / .re fva), as asm_norm and S11 oc_re_asm_norm.
  oc_ir_canon                      Oc IR text that ReLL tokenizes (corpus_text.py output rell/corpus/<rel>.parquet, function
                                   name -> text) with canon() from irsim_text.py (build_r2_qwen_sets.oc_ir_canon).
Rows the arm lacks are left out (no placeholder).
usage: qwen_sets_vuln.py <asm_norm_original|asm_norm_Oc|oc_ir_canon>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from datasets import Dataset

E = Path('/artifact/rell/workspace/exp')
V = E / 'vuln'
sys.path.insert(0, '/home/user/HermesSim-from-cluster-irsim/code')
from irsim_text import canon  # noqa: E402
sys.path.insert(0, str(E / 'qwen_clap/scripts'))
from build_r2_qwen_sets import asm_job  # noqa: E402

kind = sys.argv[1]
rows = pd.read_csv(V / 'pool/rows.csv', keep_default_na=False)
texts = {}
if kind.startswith('asm_norm'):
    arm = kind.split('_')[-1]
    k = pd.read_csv(V / 'feat' / arm / 'keys.csv', dtype=str, keep_default_na=False)
    col = 'fva' if arm == 'original' else 're_fva'
    by = defaultdict(list)
    for r, idb, a in zip(k.row, k.idb_path, k[col]):
        by[idb].append((a.lower(), int(r)))
    for path in (V / 'feat' / arm / 'disasm').glob('*_acfg_disasm.json'):
        idb = path.read_text()[:4096].split('"')[1]
        _, res = asm_job((path, by[idb]))
        texts.update(dict(res))
    info = {'source': f'feat/{arm}/disasm'}
else:
    corp = {}
    for p in (V / 'rell/corpus').rglob('*.parquet'):
        b = p.name.removesuffix('.parquet')
        d = pd.read_parquet(p)
        corp[b] = dict(zip(d.function_name, d.text))
    k = pd.read_csv(V / 'feat/Oc/keys.csv', dtype=str, keep_default_na=False)
    raw, miss = {}, []
    for r, idb in zip(k.row.astype(int), k.idb_path):
        b = idb.split('/')[-1].removesuffix('.i64')
        name = rows.func_name[r]
        t = corp.get(b, {}).get(name)
        if t is None:
            miss.append(r)
        else:
            raw[r] = t
    texts = {r: canon(t) for r, t in raw.items()}
    info = {'source': 'rell/corpus (corpus_text.py on bc_rell)', 'oc_rows_without_ir_text': len(miss),
            'missing_examples': [rows.func_name[r] for r in miss[:10]]}
order = sorted(texts)
assert all(texts[r] for r in order), 'empty text'
ds = Dataset.from_dict({'full_pool_index': order, 'bin': [rows.idb_path[r].split('/')[-1] for r in order],
                        'function_name': [rows.func_name[r] for r in order], 'text': [texts[r] for r in order]})
dst = V / 'qwen/pools' / kind
ds.save_to_disk(str(dst))
lens = pd.Series([len(texts[r]) for r in order])
info.update(rows=len(ds), median_chars=float(lens.median()), p90_chars=float(lens.quantile(.9)))
(dst / 'build.json').write_text(json.dumps(info, indent=2) + '\n')
print(kind, json.dumps(info))
