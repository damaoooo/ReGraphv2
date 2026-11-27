"""Existing vocabulary + unchanged author opcode construction for inference additions."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from rell.prepare_neural import load,digest
from rell.model_features import pad_opcode_capacity,gmn_to_s2v

def main():
 p=argparse.ArgumentParser();p.add_argument('variant',choices=['Oc','O3']);a=p.parse_args();start=time.monotonic();base=ROOT/'runs/fresh'/a.variant/'preprocessing';out=ROOT/'runs/compiler_subset'/('extra_'+a.variant);vocab=json.loads((base/'opcodes_dict.json').read_text());module=load(ROOT/'Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py')
 manifest=ROOT/'artifacts/compiler_subset/missing_features_manifest.json';jobs=[j for j in json.loads(manifest.read_text()) if j['variant']==a.variant]
 assert len(list((out/'disasm').glob('*.json')))==len(jobs)
 expected=sum(len(j['functions']) for j in jobs)
 data=module.create_functions_dict(str(out/'disasm'),vocab)
 assert sum(len(v) for v in data.values())==expected
 pad_opcode_capacity(data,len(vocab),200);existing=json.loads((base/'Dataset-1_testing/graph_func_dict_opc_200.json').read_text())
 for binary,functions in data.items():
  target=existing.setdefault(binary,{})
  if set(target)&set(functions):raise ValueError('Addition overlaps existing selected features')
  target.update(functions)
 del data
 for name,body in [('graph_func_dict_opc_200.json',existing),('digraph_opcode_features_200.json',gmn_to_s2v(existing))]:
  target=out/name
  with target.with_suffix('.partial').open('w') as f:json.dump(body,f)
  target.with_suffix('.partial').replace(target)
 (out/'preprocessing_complete.json').write_text(json.dumps({'added_functions':expected,'expected_functions_manifest_sha256':digest(manifest),'extension_preprocessor_sha256':digest(__file__),'seconds':time.monotonic()-start,'vocabulary_sha256':digest(base/'opcodes_dict.json'),'author_preprocessor_sha256':digest(module.__file__),'base_features_sha256':digest(base/'Dataset-1_testing/graph_func_dict_opc_200.json'),'outputs':{name:digest(out/name) for name in ['graph_func_dict_opc_200.json','digraph_opcode_features_200.json']}},indent=2))
 print(a.variant,expected,'inference additions processed',flush=True)
if __name__=='__main__':main()
