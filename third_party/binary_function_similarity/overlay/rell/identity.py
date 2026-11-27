"""Inventory ELF source/target identity evidence without fuzzy name matching."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import re
import time
from rell.inputs import elf_info


def inspect_binary(job):
    rel, original_root, variants, outdir = job
    original = Path(original_root) / rel
    base = elf_info(original)
    original_names = Counter(s['name'] for s in base.get('functions', []))
    result = {'relative_path':rel, 'source_arch':Path(rel).name.split('-')[0],
              'split':Path(rel).parts[0], 'project':Path(rel).parts[1],
              'original':{k:v for k,v in base.items() if k != 'functions'},
              'original_functions':sum(original_names.values()), 'variants':{}}
    mappings = {}
    for variant, root in variants.items():
        target = Path(root) / (rel + '.re')
        if not target.exists():
            result['variants'][variant] = {'status':'missing'}
            continue
        info = elf_info(target)
        names = Counter(s['name'] for s in info.get('functions', []))
        exact = sorted(n for n in names if names[n] == original_names[n] == 1)
        unmatched = sorted(n for n in names if n not in original_names)
        ambiguous = sorted(n for n in names if names[n] > 1 or original_names[n] > 1)
        mappings[variant] = {'exact_unique_names':exact, 'unmatched_target_names':unmatched,
                             'ambiguous_names':ambiguous,
                             'missing_original_names':sorted(set(original_names)-set(names))}
        result['variants'][variant] = {**{k:v for k,v in info.items() if k != 'functions'},
            'status':'inspected', 'functions':sum(names.values()),
            'exact_unique_names':len(exact), 'unmatched_names':len(unmatched),
            'ambiguous_names':len(ambiguous),
            'generic_func_names':sum(bool(re.fullmatch(r'func\d+', n)) for n in names),
            'unmatched_examples':unmatched[:12]}
    output = Path(outdir) / (rel + '.json')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp = output.with_suffix('.partial')
    tmp.write_text(json.dumps({'summary':result,'mappings':mappings},sort_keys=True)+'\n')
    tmp.replace(output)
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--original',required=True); p.add_argument('--oc',required=True); p.add_argument('--o3',required=True)
    p.add_argument('--output',required=True); p.add_argument('--workers',type=int,default=4)
    args=p.parse_args()
    if not 1 <= args.workers <= 8: p.error('workers must be 1..8')
    start=time.monotonic(); root=Path(args.original); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    files=sorted(str(x.relative_to(root)) for x in root.glob('*/*/*') if x.is_file())
    variants={'Oc':args.oc,'O3':args.o3}
    jobs=[(rel,args.original,variants,str(out/'symbols')) for rel in files]
    summary={'binary_count':len(files),'variants':{},'original':{},'identity_policy':'Exact unique ELF names are evidence only; unmatched/ambiguous symbols require IDA source mapping before formal use.'}
    original_formats=Counter(); counts={v:Counter() for v in variants}
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn')) as pool, (out/'binaries.jsonl.partial').open('w') as dst:
        for i,row in enumerate(pool.map(inspect_binary,jobs,chunksize=1)):
            dst.write(json.dumps(row,sort_keys=True)+'\n'); dst.flush()
            original_formats[str(row['original'])]+=1
            for v,r in row['variants'].items():
                counts[v][r['status']]+=1
                if r['status']=='inspected':
                    for key in ['functions','exact_unique_names','unmatched_names','ambiguous_names','generic_func_names']:
                        counts[v][key]+=r[key]
                    counts[v][f"format:{r['type']}:{r['machine']}:{r['bits']}"]+=1
            if i%100==0: print(f'{i+1}/{len(files)} binaries; elapsed {time.monotonic()-start:.1f}s',flush=True)
    (out/'binaries.jsonl.partial').replace(out/'binaries.jsonl')
    summary.update(variants={v:dict(c) for v,c in counts.items()},original=dict(original_formats),elapsed_seconds=time.monotonic()-start)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
