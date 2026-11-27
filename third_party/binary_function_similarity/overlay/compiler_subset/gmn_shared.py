"""CPU matching inference on immutable Pool100 lists; sharded blocks, no retraining."""
import argparse,json,os,sys,time,hashlib,resource
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['NVIDIA_VISIBLE_DEVICES']='void'
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--features',required=True);p.add_argument('--functions',required=True);p.add_argument('--candidates',required=True);p.add_argument('--output',required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=8);p.add_argument('--probe-pairs');p.add_argument('--probe-reference');a=p.parse_args()
 root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'Models/GGSNN-GMN/NeuralNetwork'))
 import networkx as nx
 from core.gnn_model import GNNModel
 from core.build_dataset import fill_feed_dict
 from core.graph_factory_utils import str_to_scipy_sparse,pack_batch
 config=json.loads((Path(a.model)/'config.json').read_text());assert config['model_type']=='matching' and config['batch_size']==20
 config['checkpoint_dir']=a.model+'/checkpoints';fdict=json.loads(Path(a.features).read_text());funcs=pd.read_csv(a.functions);assert not funcs.full_pool_index.duplicated().any();lookup={int(r.full_pool_index):(r.idb_path,r.fva) for r in funcs.itertuples()}
 @lru_cache(maxsize=20000)
 def decode(i):
  b,ea=lookup[int(i)];f=fdict[b][ea];return nx.DiGraph(str_to_scipy_sparse(f['graph'])),str_to_scipy_sparse(f['opc'])
 class Generator:
  def __init__(self,left,right):self.left=left;self.right=right
  def pairs(self):
   for k in range(0,len(self.left),20):
    graphs=[];features=[]
    for j in range(k,k+20):
     i=j%len(self.left);g1,f1=decode(self.left[i]);g2,f2=decode(self.right[i]);graphs.append((g1,g2));features.append((f1,f2))
    yield pack_batch(graphs,features,True,nofeatures_size=config['bb_features_size'])
 initial=np.array(list(lookup)[:20]);m=GNNModel(config);m._model_initialize(Generator(initial,initial),is_training=False);m._create_tfsaver();m._restore_model()
 def scores(left,right):
  result=[]
  for batch in Generator(left,right).pairs():result.extend(m._session.run(m._tensors['metrics']['evaluation']['pair_similarity'],feed_dict=fill_feed_dict(m._placeholders,batch)))
  result=np.asarray(result[:len(left)],dtype=np.float32)
  if not np.isfinite(result).all():raise ValueError('Nonfinite GMN output')
  return result
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if a.probe_pairs:
  reverse={v:k for k,v in lookup.items()};pairs=pd.read_csv(a.probe_pairs);left=np.array([reverse[(r.idb_path_1,r.fva_1)] for r in pairs.itertuples()]);right=np.array([reverse[(r.idb_path_2,r.fva_2)] for r in pairs.itertuples()]);start=time.monotonic();s=scores(left,right);ref=np.load(a.probe_reference);delta=float(np.max(np.abs(s-ref)));assert np.allclose(s,ref,rtol=0,atol=5e-6)
  (out/'probe.json').write_text(json.dumps({'pairs':len(s),'max_absolute_difference':delta,'seconds':time.monotonic()-start,'passed':True}));return
 common=Path(a.candidates);publication=json.loads((common/'PUBLISHED.json').read_text());assert publication['protocol']=='cpu_seed42_v1'
 identity={'source_sha256':sha(__file__),'features_sha256':sha(a.features),'function_list_sha256':sha(a.functions),'checkpoints':{x.name:sha(x) for x in (Path(a.model)/'checkpoints').glob('*') if x.is_file()},'model':'GMN_matching','batch_size':20,'dtype':'float32','pool':100,'shards':a.shards,'publication_sha256':sha(common/'PUBLISHED.json')}
 counter=0
 for subset in ['talos_gcc','talos_clang']:
  directory=common/subset;manifest=json.loads((directory/'MANIFEST.json').read_text());assert sha(directory/'MANIFEST.json')==publication['subsets'][subset]['manifest_sha256'];assert manifest['protocol']['name']=='cpu_seed42_v1'
  def verified(name):
   path=directory/name;entry=manifest['files'][name]
   if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:raise ValueError('Candidate transfer mismatch '+name)
   arr=np.load(path,mmap_mode='r');assert list(arr.shape)==entry['shape'] and str(arr.dtype)==entry['dtype'];return arr
  pool=verified('pool_rows.npy');assert all(int(i) in lookup for i in pool)
  for task in ['XA','XO','XV','XM']:
   anchors=verified(task+'/anchors.npy');positive=verified(task+'/positives.npy');names=sorted(k for k in manifest['files'] if k.startswith(task+'/neg_p100_'));offset=0
   for name in names:
    entry=manifest['files'][name];count=entry['shape'][0];begin=offset;offset+=count;counter+=1
    if (counter-1)%a.shards!=a.shard:continue
    target=out/subset/task/Path(name).stem;target.mkdir(parents=True,exist_ok=True);marker=target/'complete.json'
    if marker.exists():
     old=json.loads(marker.read_text());assert old['identity']==identity and sha(target/'ranks.npy')==old['ranks_sha256'];continue
    negative=verified(name);assert negative.shape==(count,99);ranks=np.empty(count,dtype=np.int32);start=time.monotonic()
    for b in range(0,count,64):
     end=min(b+64,count);aa=anchors[begin+b:begin+end];pp=positive[begin+b:begin+end];nn=negative[b:end];candidates=np.column_stack([pp,nn]);left=np.repeat(aa,100);s=scores(left,candidates.ravel()).reshape(-1,100);ranks[b:end]=1+np.sum(s[:,1:]>s[:,:1],axis=1)
     if b%1024==0:print(json.dumps({'shard':a.shard,'subset':subset,'task':task,'block':name,'queries_done':end,'queries':count,'seconds':time.monotonic()-start}),flush=True)
    np.save(target/'ranks.npy',ranks);marker.write_text(json.dumps({'identity':identity,'candidate_manifest_sha256':sha(directory/'MANIFEST.json'),'subset':subset,'task':task,'begin':begin,'end':offset,'queries':count,'seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'ranks_sha256':sha(target/'ranks.npy')},indent=2));print('COMPLETED',target,flush=True)
 m._session.close()
if __name__=='__main__':main()
