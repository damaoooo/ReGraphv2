"""Publish baseline-owned Pool100 candidate lists after unchanged sampler tests pass."""
import json,sys,subprocess,datetime,os,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from compiler_subset.score_shared import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--catalog-eligible',action='store_true');a=p.parse_args()
 rows=Path('runs/compiler_subset/coverage/'+('catalog_eligible_common_rows.npy' if a.catalog_eligible else 'verified_common_rows.npy'));proof=Path('reports/compiler_subset/'+('CATALOG_ELIGIBLE_COMMON_POOL.json' if a.catalog_eligible else 'VERIFIED_COMMON_POOL.json'));sampler='compiler_subset/'+('shared_sampler_catalog_eligible' if a.catalog_eligible else 'shared_sampler');path_marker=Path('runs/compiler_subset/coverage/'+('catalog_eligible_candidates_path.txt' if a.catalog_eligible else 'matched_candidates_path.txt'));assert json.loads(proof.read_text())['row_ids_sha256']==sha(rows)
 root=Path('runs/compiler_subset/shared/cpu_seed42_v1_matched_'+sha(rows)[:12]);root.mkdir(parents=True,exist_ok=True);(root/'logs').mkdir(exist_ok=True)
 def one(subset):
  for script in ['sample_candidates','test_candidates']:
   if script=='sample_candidates' and (root/subset/'MANIFEST.json').exists():continue
   command=[sys.executable,sampler+'/'+script+'.py',subset,str(root)] if script=='sample_candidates' else [sys.executable,sampler+'/test_candidates.py',str(root/subset)]
   with (root/'logs'/(subset+'_'+script+'.log')).open('a') as log:subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  assert json.loads((root/'tests'/(subset+'.json')).read_text())['result']=='PASS'
  return subset,{'manifest_sha256':sha(root/subset/'MANIFEST.json'),'tests':'PASS','test_report':'tests/'+subset+'.json'}
 if (root/'PUBLISHED.json').exists():path_marker.write_text(str(root.resolve())+'\n');print(root,flush=True);return
 with ThreadPoolExecutor(max_workers=2) as ex:subsets=dict(ex.map(one,['talos_gcc','talos_clang']))
 publication={'protocol':'cpu_seed42_v1','scope':'matched exact feature-covered pool; Pool100 only; separate from original full pool','published_at':datetime.datetime.now().astimezone().isoformat(),'eligibility_proof_sha256':sha(proof),'subsets':subsets}
 tmp=root/'PUBLISHED.partial';tmp.write_text(json.dumps(publication,indent=2)+'\n');tmp.replace(root/'PUBLISHED.json');(root/'PUBLISHED.json').chmod(0o444)
 path_marker.write_text(str(root.resolve())+'\n');print(root,flush=True)
if __name__=='__main__':main()
