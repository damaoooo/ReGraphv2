"""Invoke proven author preprocessing with complete-coverage checks.

Run inside rell-gmn:cpu for opcode preprocessing, or rell-s2v:cpu for manual
annotations. Input directories must have verified complete fresh feature coverage.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


def load(path):
    spec=importlib.util.spec_from_file_location('author_preprocessing',str(path))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--splits',nargs='+',choices=['training','validation','testing'],default=['training','validation'])
    p.add_argument('--manual',action='store_true');a=p.parse_args()
    repo=Path(__file__).resolve().parents[1];sys.path.insert(0,str(repo))
    a.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();family='manual' if a.manual else 'opcode'
    module=load(repo/('Models/GNN-s2v/Preprocessing/digraph_numerical_features.py' if a.manual else 'Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py'))
    sources={s:json.loads((a.features/s/'complete.json').read_text()) for s in a.splits}
    for split,source in sources.items():
        prefix='acfg_features' if a.manual else 'acfg_disasm'
        for name,expected_sha in source['output_hashes'].items():
            if name.startswith(prefix+'_') and digest(a.features/split/name)!=expected_sha:
                raise ValueError('Raw feature checksum mismatch: '+name)
    vocabulary=a.output/'opcodes_dict.json'
    if not a.manual:
        if not vocabulary.exists():
            if not {'training','validation'}.issubset(a.splits):raise ValueError('Vocabulary requires train+validation, never testing')
            linked=a.output/'vocabulary_inputs';linked.mkdir(exist_ok=True)
            for split in ['training','validation']:
                source=a.features/split/('acfg_disasm_Dataset-1_'+split)
                for f in sorted(source.glob('*.json')):
                    link=linked/(split+'_'+f.name)
                    if not link.exists():link.symlink_to(os.path.relpath(f.resolve(),link.parent.resolve()))
            vocab=module.get_top_opcodes(str(linked),200)
            if not 0 < len(vocab) <= 200:raise ValueError('Empty or oversized author opcode vocabulary')
            vocabulary.write_text(json.dumps(vocab))
        else:vocab=json.loads(vocabulary.read_text())
    for split in a.splits:
        output=a.output/('Dataset-1_'+split);output.mkdir(exist_ok=True)
        marker=output/(family+'_complete.json')
        identity={'source_complete_sha256':digest(a.features/split/'complete.json'),
                  'preprocessor_sha256':digest(Path(module.__file__)),'family':family,
                  'vocabulary_sha256':None if a.manual else digest(vocabulary)}
        if not a.manual and len(vocab) < 200:
            identity['unused_zero_opcode_columns'] = 200 - len(vocab)
        if marker.exists():
            old=json.loads(marker.read_text())
            if old['identity']!=identity:raise ValueError('Preprocessing cache identity differs')
            for name,sha in old['outputs'].items():
                if digest(output/name)!=sha:raise ValueError('Preprocessed output corrupted')
            continue
        prefix='acfg_features' if a.manual else 'acfg_disasm'
        source=a.features/split/(prefix+'_Dataset-1_'+split)
        data=module.create_functions_dict(str(source),2 if a.manual else vocab)
        if not a.manual:
            from rell.model_features import pad_opcode_capacity
            pad_opcode_capacity(data, len(vocab), 200)
        count=sum(len(v) for v in data.values())
        expected=sources[split]['counts']['numerical' if a.manual else 'disasm']['required']
        if count!=expected:raise ValueError('Author preprocessing lost functions: %s != %s'%(count,expected))
        filename='digraph_numerical_features.json' if a.manual else 'graph_func_dict_opc_200.json'
        dest=output/filename;tmp=dest.with_suffix('.partial')
        with tmp.open('w') as f:json.dump(data,f)
        tmp.replace(dest);outputs={filename:digest(dest)}
        if not a.manual:
            from rell.model_features import gmn_to_s2v
            converted=gmn_to_s2v(data);dest=output/'digraph_opcode_features_200.json'
            tmp=dest.with_suffix('.partial')
            with tmp.open('w') as f:json.dump(converted,f)
            tmp.replace(dest);outputs[dest.name]=digest(dest)
            del converted
        del data
        marker.write_text(json.dumps({'identity':identity,'functions':count,'outputs':outputs},indent=2)+'\n')
        print(json.dumps({'split':split,'family':family,'functions':count,'elapsed_seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':main()
