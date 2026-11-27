"""S11: function tables for FSS / Catalog1 on the EIR .re pool features (same logic as baselines/scripts/sig_tables.py,
with fva = the EIR .re address found by name, eir_rows.parquet status ok)."""
import json, sys
from pathlib import Path
import pandas as pd

CODE = Path('/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell')
sys.path.insert(0, str(CODE))
from compiler_subset.catalog_eligibility import supported  # noqa: E402

P = Path('/artifact/rell/workspace/exp/baselines/pool/coreutils/EIR')
er = pd.read_parquet(P / 'eir_rows.parquet')
er = er[er.status == 'ok']
rows = pd.DataFrame({'full_pool_index': er.row.astype(int), 'idb_path': er.idb_path, 'fva': er.eir_fva.str.lower()})
fss = pd.read_csv(P / 'fss_hashed/features.csv', usecols=['path', 'address'], dtype=str)
have = set(zip(fss.path, fss.address.str.lower()))
mask_f = [(b, a) in have for b, a in zip(rows.idb_path, rows.fva)]
cat = pd.read_csv(P / 'catalog.csv', dtype=str, keep_default_na=False)
cmap = {(r[0], r[1].lower()): r for r in cat.itertuples(index=False)}
mask_c = [(b, a) in cmap and supported(cmap[(b, a)][2], cmap[(b, a)][3]) for b, a in zip(rows.idb_path, rows.fva)]
rows[mask_f].to_csv(P / 'functions_fss.csv', index=False)
rows[mask_c].to_csv(P / 'functions_catalog1.csv', index=False)
print(json.dumps({'rows': len(rows), 'fss': int(sum(mask_f)), 'catalog1': int(sum(mask_c))}))
