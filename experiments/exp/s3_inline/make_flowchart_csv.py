"""S3 step 1a: merged Talos flowchart CSV per Dataset-1 variant, in the order rell.fresh_pipeline used
(binaries sorted by idb_path, each binary's worker rows in their original order), as input of rell/protocol.py.
usage: make_flowchart_csv.py <tables dir> <out dir>
"""
import sys
from pathlib import Path

import pandas as pd

tables, out = Path(sys.argv[1]), Path(sys.argv[2])
COLS = ['idb_path', 'fva', 'func_name', 'start_ea', 'end_ea', 'bb_num', 'bb_list', 'hashopcodes']
for variant in ['original', 'Oc']:
    if not (tables / f'flowchart_dataset1_{variant}.parquet').exists():  # inline parts arrive at different times
        print(variant, 'not collected yet, skipped')
        continue
    d = pd.read_parquet(tables / f'flowchart_dataset1_{variant}.parquet')
    assert list(d.columns[:8]) == COLS, d.columns
    d = d.sort_values('idb_path', kind='stable')[COLS]
    assert not d.duplicated(['idb_path', 'fva']).any()
    o = out / variant
    o.mkdir(parents=True, exist_ok=True)
    d.to_csv(o / 'flowchart_Dataset-1.csv', index=False)
    print(variant, len(d), 'rows', d.idb_path.nunique(), 'binaries')
