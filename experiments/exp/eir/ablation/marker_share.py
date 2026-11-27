"""S11: share of ablation functions (pool_rows_r2_eir) whose EIR .re CLAP assembly / DEJINA pseudocode contains rev.ng's
newpc marker strings ("0x<addr>:Code_<isa>", source address + ISA name). Records keyed by 'i' = keys.parquet row.
Writes eir/ablation/marker_share.json.
"""
import json
import re
from pathlib import Path

import numpy as np

E = Path('/artifact/rell/workspace/exp')
abl = set(np.load(E / 'pools/coreutils/pool_rows_eir.npy').tolist())
PAT = re.compile(r'0x[0-9a-f]+:Code_[A-Za-z0-9_]+')
res = {}
for name, d, field in (('CLAP asm', 'clap-export', 'asm'), ('DEJINA pseudocode', 'dejina-pseudo', None)):
    n = hit = 0
    isas = {}
    for f in sorted((Path('/artifact/rell/workspace/data/eir-re') / d / 'EIR').glob('*.jsonl')):
        for line in f.open():
            r = json.loads(line)
            if r['i'] not in abl:
                continue
            body = r.get(field) if field else next((v for k, v in r.items() if k not in ('dataset', 'variant', 'key', 'i', 'fva') and v), None)
            if not body:
                continue
            text = json.dumps(body) if not isinstance(body, str) else body
            n += 1
            m = PAT.findall(text)
            if m:
                hit += 1
                for x in m[:1]:
                    isa = x.split(':Code_')[1]
                    isas[isa] = isas.get(isa, 0) + 1
    res[name] = {'functions': n, 'with_marker': hit, 'share': hit / n if n else None, 'isa_names': isas}
(E / 'eir/ablation/marker_share.json').write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
