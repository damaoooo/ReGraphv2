"""CPU-only cached author s2v embeddings; no training or model-code changes."""
import argparse,json,os,sys,time,hashlib,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['NVIDIA_VISIBLE_DEVICES']='void'
import numpy as np
import pandas as pd

def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--features',required=True);p.add_argument('--functions',required=True);p.add_argument('--output',required=True);p.add_argument('--probe',action='store_true');a=p.parse_args()
 root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'Models/GNN-s2v/NeuralNetwork'))
 from core.s2v_model import S2VModel
 from core.pair_factory_utils import str_to_scipy_sparse,pad_features_matrix,pad_matrix_list
 from core.build_dataset import build_testing_generator,fill_feed_dict
 modeldir=Path(a.model);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():
  old=json.loads((out/'complete.json').read_text())
  assert old['features_sha256']==sha(a.features) and old['function_list_sha256']==sha(a.functions) and old['config_sha256']==sha(modeldir/'config.json') and old['embedding_sha256']==sha(out/'embeddings.npy')
  if a.probe and not old['probe'].get('passed'):raise ValueError('Existing cache lacks requested reference probe; preserve it and use separate probe output')
  print('Verified existing embedding cache',out,flush=True);return
 config=json.loads((modeldir/'config.json').read_text());assert config['network_type']=='annotations' and config['features_type']=='opc'
 config['checkpoint_dir']=str(modeldir/'checkpoints');config['testing']['features_testing_path']['opc']=a.features
 model=S2VModel(config);model._model_initialize();model._create_tfsaver();model._restore_model()
 funcs=pd.read_csv(a.functions,dtype={'idb_path':str,'fva':str});assert not funcs.duplicated(['idb_path','fva']).any()
 features=json.loads(Path(a.features).read_text());batch_size=config['batch_size'];start=time.monotonic();dim=config['embedding_size']
 output=out/'embeddings.npy';partial=out/'embeddings.partial.npy';result=np.lib.format.open_memmap(partial,mode='w+',dtype=np.float32,shape=(len(funcs),dim))
 for begin in range(0,len(funcs),batch_size):
  positions=np.arange(begin,begin+batch_size)%len(funcs);fs=[];adj=[]
  for i in positions:
   row=funcs.iloc[i];f=features[row.idb_path][row.fva]
   adj.append(str_to_scipy_sparse(f['adj_mat']));fs.append(pad_features_matrix(str_to_scipy_sparse(f['features_mat']),config['length_raw_features'])[0])
  feed={model._network.placeholders['x_1']:pad_matrix_list(fs,config['max_num_vertices'],False,'annotations'),model._network.placeholders['adj_1']:pad_matrix_list(adj,config['max_num_vertices'],True,'annotations')}
  vec=model._session.run(model._network.tensors['embeddings']['embedding_1'],feed_dict=feed)
  if not np.isfinite(vec).all():raise ValueError('Nonfinite embedding')
  count=min(batch_size,len(funcs)-begin);result[begin:begin+count]=vec[:count]
  if begin%(batch_size*100)==0:result.flush();print(json.dumps({'functions':begin+count,'total':len(funcs),'seconds':time.monotonic()-start}),flush=True)
 result.flush()
 gate={}
 if a.probe:
  # Fixed reference pairs; author inference packing/network/tensor are executed unchanged.
  rng=np.random.default_rng(198);left=rng.integers(0,len(funcs),2000);right=rng.integers(0,len(funcs),2000)
  frame=pd.DataFrame({'idb_path_1':funcs.idb_path.iloc[left].to_numpy(),'fva_1':funcs.fva.iloc[left].to_numpy(),'idb_path_2':funcs.idb_path.iloc[right].to_numpy(),'fva_2':funcs.fva.iloc[right].to_numpy()});pairpath=out/'reference_pairs.csv';frame.to_csv(pairpath,index=False)
  gen=build_testing_generator(config,str(pairpath));scores=[]
  for batch in gen.pairs():scores.extend(model._session.run(model._network.tensors['metrics']['evaluation']['pair_similarity'],feed_dict=fill_feed_dict(model._network.placeholders,batch,'annotations')))
  scores=np.asarray(scores[:len(frame)],dtype=np.float32);cached=np.sum(result[left]*result[right],axis=1,dtype=np.float32);delta=np.abs(scores-cached)
  if not np.allclose(scores,cached,atol=5e-6,rtol=0):raise ValueError('Cached embeddings differ from author test scoring: '+str(delta.max()))
  gate={'reference':'unchanged author build_testing_generator and pair_similarity test tensor','pairs':len(frame),'max_absolute_difference':float(delta.max()),'absolute_tolerance':5e-6,'relative_tolerance':0,'tolerance_basis':'float32 batch GEMM/reduction context,64-dimensional dot product; no rank/tie tolerance','passed':True}
 norms=np.linalg.norm(result,axis=1);zero_norm_count=int(np.sum(norms==0))
 partial.replace(output);funcs.to_csv(out/'functions.csv',index=False)
 evidence={'functions':len(funcs),'dimension':dim,'dtype':'float32','normalization':'author TF l2_normalize output, no renormalization','batch_size':batch_size,'seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'features_sha256':sha(a.features),'function_list_sha256':sha(a.functions),'config_sha256':sha(modeldir/'config.json'),'training_complete':json.loads((modeldir/'training_complete.json').read_text()),'probe':gate,'embedding_sha256':sha(output),'zero_norm_functions':zero_norm_count,'checkpoint_sha256':{x.name:sha(x) for x in (modeldir/'checkpoints').glob('*') if x.is_file()}}
 (out/'complete.json').write_text(json.dumps(evidence,indent=2)+'\n');model._session.close();print(json.dumps(evidence),flush=True)
if __name__=='__main__':main()
