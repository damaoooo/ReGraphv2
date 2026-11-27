"""S11 v2 (user, 11-05): remove rev.ng's ISA / pc tags from the EIR .re texts that CLAP and DEJINA read, the same idea as
removing addresses in normalized assembly. Every "0x<hex>:Code_<isa>" (and IDA's partial views of it, e.g. "f24:Code_x86_64",
":Code_x86_64", "Code_x86_64") becomes the placeholder PC. Writes copies of the eir-re jsonl exports to
eir/ablation/eir_inputs_noisa/{clap-export,dejina-pseudo}/ (all records, same keys), then counts what is left with a broad,
case-insensitive pattern (code_?<isa>) over every record; must be 0. Also checks the two Qwen EIR pools with the broad pattern
(they are unchanged if it finds nothing). Writes eir/ablation/strip_isa.json.
"""
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_from_disk

R = Path('/artifact/rell/workspace/data/eir-re')
A = Path('/artifact/rell/workspace/exp/eir/ablation')
ISA = r'(?:arm_thumb|arm|aarch64|mips64el|mips64|mipsel|mips|x86_64|x86)'
TAG = re.compile(r'(?:0x)?[0-9A-Fa-f]*:?Code_' + ISA + r'(?![A-Za-z0-9_])')
BROAD = re.compile(r'code_?(?:arm|thumb|aarch64|mips|x86)', re.I)
res = {}
for sub, field in (('clap-export', 'asm'), ('dejina-pseudo', 'code')):
    out = A / 'eir_inputs_noisa' / sub
    out.mkdir(parents=True, exist_ok=True)
    nrec = nchg = nrep = left = 0
    for f in sorted((R / sub / 'EIR').glob('*.jsonl')):
        with open(out / f.name, 'w') as fo:
            for line in f.open():
                r = json.loads(line)
                v = r.get(field)
                if v:
                    nrec += 1
                    if isinstance(v, dict):
                        new = {}
                        for k, s in v.items():
                            s2, n = TAG.subn('PC', s)
                            new[k] = s2; nrep += n
                        changed = new != v
                        r[field] = new
                        left += sum(len(BROAD.findall(s)) for s in new.values())
                    else:
                        s2, n = TAG.subn('PC', v)
                        nrep += n; changed = n > 0
                        r[field] = s2
                        left += len(BROAD.findall(s2))
                    nchg += changed
                fo.write(json.dumps(r) + '\n')
    res[sub] = {'records': nrec, 'records_changed': nchg, 'replacements': nrep, 'left_broad_matches': left}
    print(sub, res[sub])
for pool in ('eir_re_asm_norm', 'eir_ir_canon'):
    ds = load_from_disk(str(A / f'qwen_pools/coreutils_{pool}'))
    left = sum(len(BROAD.findall(t)) for t in ds['text'])
    res[f'qwen {pool}'] = {'left_broad_matches': left}
    print(pool, left)
(A / 'strip_isa.json').write_text(json.dumps(res, indent=1))
assert all(v['left_broad_matches'] == 0 for v in res.values()), res
