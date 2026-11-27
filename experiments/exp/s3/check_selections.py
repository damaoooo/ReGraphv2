"""S3: check the Talos selections (training / validation / testing, original and Oc .re): no function under
5 basic blocks, no repeated hashopcodes within a group (project, library, func_name) (Talos dedups globally, so also none
across groups), no (idb_path, fva) twice. Writes talos/selection_check.json."""
import json
from pathlib import Path

import pandas as pd

T = Path('/artifact/rell/workspace/exp/talos')
out = {}
for v in ['original', 'Oc']:
    for split in ['training', 'validation', 'testing']:
        d = pd.read_csv(T / v / 'protocol' / f'{split}_Dataset-1.csv', index_col=0, dtype=str, keep_default_na=False)
        bb = d.bb_num.astype(int)
        r = {'functions': len(d), 'binaries': int(d.idb_path.nunique()), 'groups': int(d.groupby(['project', 'library', 'func_name']).ngroups),
             'min_bb': int(bb.min()), 'below_5_bb': int((bb < 5).sum()),
             'dup_hash_within_group': int(d.duplicated(['project', 'library', 'func_name', 'hashopcodes']).sum()),
             'dup_hash_global': int(d.duplicated('hashopcodes').sum()), 'dup_key': int(d.duplicated(['idb_path', 'fva']).sum()),
             'projects': d.project.value_counts().to_dict()}
        assert r['below_5_bb'] == 0 and r['dup_hash_within_group'] == 0 and r['dup_key'] == 0, (v, split, r)
        out[f'{v}/{split}'] = r
        print(v, split, r, flush=True)
(T / 'selection_check.json').write_text(json.dumps(out, indent=1))
