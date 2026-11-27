"""S5: function tables for the signature methods of one pool (dataset x input).

functions_fss.csv: pool rows whose (idb_path, fva) has an author FSS hash (fss_hashed/features.csv).
functions_catalog1.csv: pool rows whose Catalog1-128 row is valid (compiler_subset.catalog_eligibility.supported,
which also rejects the author's min_function_size_error sentinel in either string or list form).
Rows: full_pool_index = keys `row`; fva = original fva or Oc re_fva (lowercase hex).
usage: sig_tables.py <dataset> <original|Oc>
"""
import json
import sys
from pathlib import Path

import pandas as pd

CODE = Path('/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell')
sys.path.insert(0, str(CODE))
from compiler_subset.catalog_eligibility import supported  # noqa: E402

dataset, variant = sys.argv[1], sys.argv[2]
P = Path('/artifact/rell/workspace/exp/baselines/pool') / dataset / variant
keys = pd.read_csv(P.parent / 'keys.csv', dtype=str, keep_default_na=False)
col = 'fva' if variant == 'original' else 're_fva'
if variant in ('O0', 'O3', 'MG', 'GMG', 'GO0', 'GO3', 'GOc'):  # + Ghidra tiers (2026-11-13)
     # MG = MMAT_GENERATED .re. 2026-11-10: fva in the O0/O3 .re from Cluster's per-row table
    tb = pd.read_csv((lambda d: f'{d}/rows_{dataset}_{variant}.tsv')(next(d for d in (f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}_v2', f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}') if __import__('os').path.exists(d))), sep='\t', dtype=str)
    import os; al = f'/artifact/rell/workspace/data/clap-export-{variant}/{dataset}_{variant}_alias/rows_{dataset}_{variant}_alias.tsv'
    tb = pd.concat([tb, pd.read_csv(al, sep='\t', dtype=str)]) if os.path.exists(al) else tb
    m = dict(zip(tb.i.astype(int), tb[f're_fva_{variant}'])); keys['re_fva_lvl'] = [m.get(int(r), '') for r in keys.row]; col = 're_fva_lvl'
rows = pd.DataFrame({'full_pool_index': keys.row.astype(int), 'idb_path': keys.idb_path, 'fva': keys[col].str.lower()})
fss = pd.read_csv(P / 'fss_hashed/features.csv', usecols=['path', 'address'], dtype=str)
have = set(zip(fss.path, fss.address.str.lower()))
mask_f = [(b, a) in have for b, a in zip(rows.idb_path, rows.fva)]
cat = pd.read_csv(P / 'catalog.csv', dtype=str, keep_default_na=False)
cols = list(cat.columns)
cmap = {(r[0], r[1].lower()): r for r in cat.itertuples(index=False)}
mask_c = [(b, a) in cmap and supported(cmap[(b, a)][2], cmap[(b, a)][3]) for b, a in zip(rows.idb_path, rows.fva)]
rows[mask_f].to_csv(P / 'functions_fss.csv', index=False)
rows[mask_c].to_csv(P / 'functions_catalog1.csv', index=False)
print(json.dumps({'dataset': dataset, 'variant': variant, 'pool_rows': len(rows), 'fss_ok': int(sum(mask_f)),
                  'catalog1_ok': int(sum(mask_c)), 'catalog_columns': cols}))
