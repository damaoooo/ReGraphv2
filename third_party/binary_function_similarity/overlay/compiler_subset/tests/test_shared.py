import json
import numpy as np
import pytest
from compiler_subset.score_shared import verify_shared,sha

def fixture(tmp_path):
 root=tmp_path/'cpu_seed42_v1';d=root/'talos_gcc';d.mkdir(parents=True)
 np.save(d/'pool_rows.npy',np.array([1,2],dtype=np.uint32));f=d/'pool_rows.npy'
 m={'subset':'talos_gcc','complete':True,'protocol':{'name':'cpu_seed42_v1','seed':42,'max_queries':100000,'pool_sizes':[100,10000],'negatives_with_replacement':True},'env':{'torch_imported':False},'files':{'pool_rows.npy':{'bytes':f.stat().st_size,'sha256':sha(f),'dtype':'uint32','shape':[2]}}}
 (d/'MANIFEST.json').write_text(json.dumps(m));(root/'PUBLISHED.json').write_text(json.dumps({'protocol':'cpu_seed42_v1','subsets':{'talos_gcc':{'manifest_sha256':sha(d/'MANIFEST.json'),'tests':'PASS'}}}));return d,m

def test_cpu_publication_needs_no_scores(tmp_path):
 d,m=fixture(tmp_path);assert verify_shared(d,tmp_path/'cache.json')[0]==m
 assert not list(d.glob('*rank*'))

def test_reject_superseded_and_unpublished(tmp_path):
 d,m=fixture(tmp_path);m['protocol']['name']='cuda_seed42';(d/'MANIFEST.json').write_text(json.dumps(m))
 with pytest.raises(ValueError,match='CPU protocol'):verify_shared(d,tmp_path/'cache.json')
 m['protocol']['name']='cpu_seed42_v1';(d/'MANIFEST.json').write_text(json.dumps(m));(d.parent/'PUBLISHED.json').unlink()
 with pytest.raises(ValueError,match='not yet'):verify_shared(d,tmp_path/'cache.json')

def test_candidate_mutation_rejected(tmp_path):
 d,m=fixture(tmp_path);cache=tmp_path/'cache.json';verify_shared(d,cache);np.save(d/'pool_rows.npy',np.array([2,1],dtype=np.uint32))
 with pytest.raises(ValueError,match='hash mismatch'):verify_shared(d,cache)

def test_task_x86_means_32_bits():
 import pandas as pd
 from compiler_subset.score_shared import validate_task
 frame=pd.DataFrame({'arch':['x86','arm32','arm64'],'ver':['9','9','9'],'opt':['O0','O0','O0']})
 with pytest.raises(ValueError):validate_task(frame,'XA',np.array([0]),np.array([1]))
 validate_task(frame,'XA',np.array([0]),np.array([2]))

def test_pool100_only_manifest(tmp_path):
 d,m=fixture(tmp_path);m['protocol']['pool_sizes']=[100];(d/'MANIFEST.json').write_text(json.dumps(m));(d.parent/'PUBLISHED.json').write_text(json.dumps({'protocol':'cpu_seed42_v1','subsets':{'talos_gcc':{'manifest_sha256':sha(d/'MANIFEST.json'),'tests':'PASS'}}}))
 assert verify_shared(d,tmp_path/'cache.json')[0]['protocol']['pool_sizes']==[100]
