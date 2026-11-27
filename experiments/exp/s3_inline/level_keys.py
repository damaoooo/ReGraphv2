"""S3: key columns of every ReLL test_final_set (7 levels x {Dataset-1, coreutils}), row = position in the
level's test_final_set/train_dataset_pool (the row ReLL embeds).
Dataset-1: bin = '<project>/<build>_<lib>' parsed from file_path (.../functions/test/<project>/<build>_<lib>_functions/x.ll).
coreutils: bin = binary_name ('coreutils/<build>_<program>'), plus fva.
usage: level_keys.py <out dir>
"""
import sys
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

DATA = Path('/artifact/rell/workspace/data')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
import os
LEVELS = os.environ.get('POOL_LEVELS', 'Oc').split(',')
D1 = os.environ.get('D1_FUSED', 'Dataset-1-inline-{L}-fused')
CU = os.environ.get('CU_FUSED', 'Coreutils-inline-{L}-fused')
for L in LEVELS:
  if (DATA / D1.format(L=L) / 'test_final_set/train_dataset_pool').exists():  # inline parts arrive at different times
    ds = load_from_disk(str(DATA / D1.format(L=L) / 'test_final_set/train_dataset_pool'))
    d = ds.select_columns(['file_path', 'function_name', 'opt_level']).to_pandas()
    p = d.file_path.str.extract(r'/functions/test/(?P<proj>[^/]+)/(?P<bl>[^/]+)_functions/[^/]+\.ll$')
    assert p.notna().all().all(), d.file_path[p.proj.isna()].head()
    d = pd.DataFrame({'row': range(len(d)), 'bin': p.proj + '/' + p.bl, 'function_name': d.function_name,
                      'opt_level': d.opt_level})
    d.to_parquet(out / f'dataset1_{L}.parquet', index=False)
    print('dataset1', L, len(d), 'dup (bin,name)', int(d.duplicated(['bin', 'function_name']).sum()), flush=True)
  else:
    print('dataset1', L, 'not delivered yet, skipped')
  if (DATA / CU.format(L=L) / 'test_final_set/train_dataset_pool').exists():
    ds = load_from_disk(str(DATA / CU.format(L=L) / 'test_final_set/train_dataset_pool'))
    c = ds.select_columns(['binary_name', 'function_name', 'fva']).to_pandas()
    c = pd.DataFrame({'row': range(len(c)), 'bin': c.binary_name, 'function_name': c.function_name,
                      'fva': c.fva.str.lower()})
    c.to_parquet(out / f'coreutils_{L}.parquet', index=False)
    print('coreutils', L, len(c), 'dup (bin,fva)', int(c.duplicated(['bin', 'fva']).sum()),
          'null fva', int(c.fva.isna().sum()), flush=True)
  else:
    print('coreutils', L, 'not delivered yet, skipped')
