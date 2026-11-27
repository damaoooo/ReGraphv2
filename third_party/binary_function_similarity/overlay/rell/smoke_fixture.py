"""Construct tiny, identity-checked actual-input fixtures for neural gates only."""
import argparse
import csv
import importlib.util
import json
from collections import defaultdict
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--original-summary',type=Path)
    parser.add_argument('--output',type=Path,default=Path('artifacts/real_input_smoke'))
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('prep',root/'Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py')
    prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
    vocab=json.loads((root/'Models/GGSNN-GMN/Preprocessing/testdata/opcodes_dict.json').read_text())
    # The shipped fixed vocabulary is used for these reference smoke tests only.
    # Formal vocabularies must be independently derived from train+validation.
    groups={v:defaultdict(list) for v in ['original','Oc','O3']}
    arches={}
    reference_names={}
    if not args.original_summary:
        with (root/'IDA_scripts/IDA_flowchart/testdata_large/gt/test_flowchart.csv').open() as f:
            for r in csv.DictReader(f):reference_names[(Path(r['idb_path']).name,r['fva'])]=r['func_name']
    if args.original_summary:
        fresh=json.loads(args.original_summary.read_text())
        if fresh['success']!=fresh['total']:raise ValueError('Incomplete fresh smoke extraction')
        originals=[]
        for job in fresh['jobs']:
            if not job['settings']['auto_analysis']:raise ValueError('Fresh binaries required')
            directory=Path(job['attempt'])/'outputs'
            with (directory/'flowchart.csv').open() as f:
                for r in csv.DictReader(f):reference_names[(Path(r['idb_path']).name,r['fva'])]=r['func_name']
            originals.append(next(directory.glob('*_acfg_disasm.json')))
    else:
        originals=(root/'Models/GGSNN-GMN/Preprocessing/testdata/acfg_disasm').glob('*.json')
    for path in originals:
        data=json.loads(path.read_text())
        for idb,functions in data.items():
            arches[idb]=functions['arch']
            for addr,body in functions.items():
                name=reference_names.get((Path(idb).name,addr))
                if name:groups['original'][name].append((idb,addr,body))
    summary=json.loads((root/'artifacts/ida_re_mapped_smoke/summary.json').read_text())
    for job in summary['jobs']:
        directory=Path(job['attempt'])/'outputs'
        identity=json.loads((directory/'identity.json').read_text())
        data=json.loads(next(directory.glob('*_acfg_disasm.json')).read_text())
        for idb,functions in data.items():
            arches[idb]=functions['arch']
            for addr,body in functions.items():
                if addr in identity['accepted']:
                    groups[identity['variant']][identity['accepted'][addr]].append((idb,addr,body))
    for variant,g in groups.items():
        eligible=[(name,items) for name,items in g.items() if len({x[0] for x in items})>=2]
        eligible.sort(key=lambda pair:(sum(len(x[2]['nodes']) for x in pair[1][:2]),pair[0]))
        chosen=eligible[:3]
        if len(chosen)!=3:raise ValueError(f'Insufficient actual source identity groups for {variant}')
        out=args.output.resolve()/variant;out.mkdir(parents=True,exist_ok=True)
        graphs=defaultdict(dict);raw=defaultdict(dict);rows=[];pairs=[]
        for name,items in chosen:
            items=items[:2];pairs.append(items)
            for idb,addr,body in items:
                raw[idb]['arch']=arches[idb];raw[idb][addr]=body
                graph,nodes=prep.create_graph(body['nodes'],body['edges'])
                features=prep.create_features_matrix(nodes,body,vocab)
                graphs[idb][addr]={'graph':prep.np_to_scipy_sparse(graph),'opc':prep.np_to_scipy_sparse(features)}
                rows.append({'idb_path':idb,'fva':addr,'func_name':name})
        (out/'gmn.json').write_text(json.dumps(graphs))
        rawdir=out/'disasm';rawdir.mkdir(exist_ok=True)
        for idb,functions in raw.items():
            (rawdir/(Path(idb).stem+'_acfg_disasm.json')).write_text(json.dumps({idb:functions}))
        from rell.model_features import gmn_to_s2v
        (out/'s2v.json').write_text(json.dumps(gmn_to_s2v(graphs)))
        with (out/'train.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        for label in ['pos','neg']:
            entries=[]
            for i in range(2):
                a=pairs[i][0];b=pairs[i][1] if label=='pos' else pairs[2][1]
                entries.append({'idb_path_1':a[0],'fva_1':a[1],'idb_path_2':b[0],'fva_2':b[1],'db_type':'XM'})
            with (out/(label+'.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
        (out/'provenance.json').write_text(json.dumps({'variant':variant,'names':[n for n,_ in chosen],
            'original_fresh_summary':str(args.original_summary) if args.original_summary else None,
            'purpose':'actual-input smoke only; fixed shipped vocabulary; two-batch epochs; never formal'},indent=2)+'\n')
        print(variant,[n for n,_ in chosen])


if __name__=='__main__':main()
