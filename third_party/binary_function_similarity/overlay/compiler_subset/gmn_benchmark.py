"""Diagnostic only: unchanged author GMN matching on representative real pairs."""
import argparse,json,os,sys,time,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['NVIDIA_VISIBLE_DEVICES']='void'
import numpy as np
import pandas as pd

def main():
 p=argparse.ArgumentParser();p.add_argument('--cached',action='store_true');p.add_argument('--reference');p.add_argument('--model',required=True);p.add_argument('--features',required=True);p.add_argument('--pairs',required=True);p.add_argument('--output',required=True);a=p.parse_args()
 root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'Models/GGSNN-GMN/NeuralNetwork'))
 from core.gnn_model import GNNModel
 from core.build_dataset import build_testing_generator,fill_feed_dict
 config=json.loads((Path(a.model)/'config.json').read_text());assert config['model_type']=='matching';config['checkpoint_dir']=a.model+'/checkpoints';config['testing']['features_testing_path']=a.features
 begin=time.monotonic();gen=build_testing_generator(config,a.pairs);loaded=time.monotonic()
 m=GNNModel(config);m._model_initialize(gen,is_training=False);m._create_tfsaver();m._restore_model()
 gen._get_next_pair_it=gen._get_next_pair()
 if a.cached:
  sys.path.insert(0,str(root));from compiler_subset.gmn_cached import install_cache;cache=install_cache(gen)
 scoring_start=time.monotonic();scores=[];durations=[]
 for batch in gen.pairs():
  start=time.monotonic();s=m._session.run(m._tensors['metrics']['evaluation']['pair_similarity'],feed_dict=fill_feed_dict(m._placeholders,batch));durations.append(time.monotonic()-start);scores.extend(s)
 elapsed=time.monotonic()-scoring_start;n=len(pd.read_csv(a.pairs));scores=np.array(scores[:n]);assert np.isfinite(scores).all()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);np.save(out/'scores.npy',scores)
 evidence={'result_type':'diagnostic_timing_not_formal_metrics','model':'GMN_matching','pairs':n,'batch_size':config['batch_size'],'feature_load_seconds':loaded-begin,'scoring_seconds':elapsed,'pairs_per_second':n/elapsed,'session_seconds':sum(durations),'batch_session_median_seconds':float(np.median(durations)),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 if a.reference:
  reference=np.load(a.reference);delta=np.abs(reference-scores);evidence['max_absolute_difference']=float(delta.max());evidence['atol']=5e-6
  assert np.allclose(reference,scores,rtol=0,atol=5e-6)
 if a.cached:evidence['cache']=str(cache.cache_info())
 (out/'benchmark.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence),flush=True);m._session.close()
if __name__=='__main__':main()
