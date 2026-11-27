"""S12 ReLL Oc inference set: fused parquet (fused_task3.py on bc_rell) -> raw HF dataset (DataProcess schema, rows in
function-path order) -> python -m DataProcess.wash --max-seq-length 2048, i.e. build_split.py up to wash. The
split_train_validation step is left out: it builds positive pairs from dataset1 build names, which inference does not use.
Then each washed row is mapped to (binary, function name) through function_map.csv and to its vuln row.
usage: rell_build.py   (run with the repo .venv; cwd-independent)
"""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault('USE_TORCH', '0')
V = Path('/artifact/rell/workspace/exp/vuln')
REPO = V / 'code/regraph'
sys.path.insert(0, str(REPO))
import datasets  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from DataProcess.builder import get_dataset_features  # noqa: E402

out = V / 'rell'
split_root = out / 'fused/parquet/test'
files = [f for f in glob.glob(str(split_root / '**' / '*.parquet'), recursive=True) if pq.read_metadata(f).num_rows]
files.sort(key=lambda f: os.path.relpath(f, split_root)[: -len('.parquet')] + '_functions/')
local = out / 'build'
shutil.rmtree(local, ignore_errors=True)
local.mkdir(parents=True)
raw = datasets.Dataset.from_parquet(files, features=get_dataset_features(), cache_dir=str(local / 'cache'))
raw.save_to_disk(str(local / 'raw'))
print('raw', len(raw), flush=True)
subprocess.run([sys.executable, '-m', 'DataProcess.wash', '--dataset-path', str(local / 'raw'), '--output-path',
                str(local / 'wash'), '--num-proc', '4', '--max-seq-length', '2048'], check=True, cwd=REPO)
wash = datasets.load_from_disk(str(local / 'wash'))
print('wash', len(wash), wash.column_names, flush=True)
fmap = {}
for m in (out / 'fused/functions').rglob('function_map.csv'):
    b = m.parent.name.removesuffix('_functions')
    with open(m) as f:
        for name, fn in list(csv.reader(f))[1:]:
            fmap[f'{b}_functions/{fn}'] = (b, name)
rows = pd.read_csv(V / 'pool/rows.csv', keep_default_na=False)
k = pd.read_csv(V / 'feat/Oc/keys.csv', dtype=str, keep_default_na=False)
want = {(idb.split('/')[-1].removesuffix('.i64'), rows.func_name[int(r)]): int(r) for r, idb in zip(k.row, k.idb_path)}
recs = []
for i, fp in enumerate(wash['file_path']):
    key = '/'.join(Path(fp).parts[-2:])
    b, name = fmap[key]
    recs.append({'wash_index': i, 'binary': b, 'function_name': name, 'row': want.get((b, name), -1)})
m = pd.DataFrame(recs)
sel = m[m.row >= 0].sort_values('row')
assert not sel.row.duplicated().any()
sub = wash.select(sel.wash_index.tolist())
shutil.rmtree(out / 'infer_set', ignore_errors=True)
sub.save_to_disk(str(out / 'infer_set'))
sel.to_csv(out / 'infer_set_rows.csv', index=False)
missing = sorted(set(want.values()) - set(sel.row))
info = {'raw': len(raw), 'wash': len(wash), 'oc_rows': len(want), 'in_infer_set': len(sel), 'oc_rows_missing': len(missing),
        'missing_examples': [rows.func_name[r] + ' @ ' + rows.idb_path[r].split('_', 1)[1] for r in missing[:20]]}
(out / 'infer_set_build.json').write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))
