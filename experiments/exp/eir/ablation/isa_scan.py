"""S11 v2: where do rev.ng ISA names / pc strings appear in the EIR texts the models read? On the ablation rows, count functions
and occurrences of (a) the full pc marker "0x<hex>:Code_<isa>", (b) any other "Code_<isa>" (block labels like
bb.0x400e44_Code_arm_cloned, names), (c) bare ISA words next to Code (sanity). Prints examples of (b).
usage: isa_scan.py [after]   ('after' scans the *_noisa versions)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

E = Path('/artifact/rell/workspace/exp')
A = E / 'eir/ablation'
R = Path('/artifact/rell/workspace/data')
after = len(sys.argv) > 1 and sys.argv[1] == 'after'
abl = np.load(E / 'pools/coreutils/pool_rows_eir.npy')
ablset = set(abl.tolist())
FULL = re.compile(r'0x[0-9a-fA-F]+:Code_[A-Za-z0-9_]+')
ANY = re.compile(r'Code_(?:arm_thumb|arm|aarch64|mips64el|mips64|mipsel|mips|x86_64|x86|i386|systemz|s390x)')


def scan(name, texts):
    nf = nfull = nany = 0
    occ_full = occ_any = 0
    ex = Counter()
    for t in texts:
        if not t:
            continue
        nf += 1
        f = FULL.findall(t)
        rest = FULL.sub('', t)
        a = ANY.findall(rest)
        nfull += bool(f); nany += bool(a); occ_full += len(f); occ_any += len(a)
        if a:
            for m in re.finditer(r'\S{0,30}Code_[A-Za-z0-9_]+\S{0,10}', rest):
                ex[re.sub(r'[0-9a-fA-F]{3,}', 'H', m.group(0))] += 1
    print(f'{name}: functions {nf}; with full pc marker {nfull} ({occ_full} occ); with other Code_<isa> {nany} ({occ_any} occ)')
    for k, v in ex.most_common(8):
        print('   ', v, k)
    return {'functions': nf, 'with_pc_marker': nfull, 'pc_marker_occ': occ_full, 'with_other_isa': nany, 'other_isa_occ': occ_any}


def jsonl(d, field):
    out = []
    for f in sorted(d.glob('*.jsonl')):
        for line in f.open():
            r = json.loads(line)
            if r['i'] in ablset and r.get(field):
                v = r[field]
                out.append(v if isinstance(v, str) else '\n'.join(v.values()))
    return out


sfx = '_noisa' if after else ''
res = {}
res['CLAP asm'] = scan('CLAP asm', jsonl(A / f'eir_inputs{sfx}/clap-export' if after else R / 'eir-re/clap-export/EIR', 'asm'))
res['DEJINA pseudocode'] = scan('DEJINA pseudocode', jsonl(A / f'eir_inputs{sfx}/dejina-pseudo' if after else R / 'eir-re/dejina-pseudo/EIR', 'code'))
for pool in ('eir_re_asm_norm', 'eir_ir_canon'):
    ds = load_from_disk(str(A / f'qwen_pools/coreutils_{pool}{sfx}'))
    fpi = np.asarray(ds['full_pool_index'])
    keep = [i for i, r in enumerate(fpi) if int(r) in ablset]
    res[f'Qwen {pool}'] = scan(f'Qwen {pool}', [ds[i]['text'] for i in keep] if len(keep) < 50000 else [])
if not after:
    keys = pd.read_parquet(E / 'pools/coreutils/keys.parquet')
    rr_map = pd.read_parquet(R / 'eir/coreutils-EIR-rell/o0_row_map.parquet')
    o2r = dict(zip(rr_map.o0_row.to_numpy(), rr_map.rell_row.to_numpy()))
    rr = np.array([o2r[int(x)] for x in keys.rell_row_O0.to_numpy()[abl]])
    eir = pd.concat([pd.read_parquet(p, columns=['text_b_bodyfirst']) for p in sorted((R / 'eir/coreutils-EIR-rell/data').glob('*.parquet'))],
                    ignore_index=True)
    res['ReLL bodyfirst text'] = scan('ReLL bodyfirst text', eir.text_b_bodyfirst.to_numpy()[rr].tolist())
(A / f'isa_scan{sfx}.json').write_text(json.dumps(res, indent=1))
