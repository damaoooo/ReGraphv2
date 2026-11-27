import importlib.util,itertools,json
from pathlib import Path
import numpy as np
from compiler_subset.shared_sampler import sample_candidates as adapted

def test_published_sampler_algorithm_unchanged_for_matched_adapter():
 provenance=json.loads(Path('compiler_subset/shared_sampler/PROVENANCE.json').read_text());source=Path(provenance['source'])/'sample_candidates.py'
 spec=importlib.util.spec_from_file_location('published_cpu_sampler_reference',source);reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
 builds=list(itertools.product(['x','arm'],[32,64],['7','9'],['O0','O1']))*2
 ctx={'pool':np.arange(len(builds),dtype=np.uint32),'grp':np.repeat([0,1],16),'fam':np.array([r[0] for r in builds]),'bits':np.array([r[1] for r in builds]),'ver':np.array([r[2] for r in builds]),'opt':np.array([r[3] for r in builds]),'members':{0:list(range(16)),1:list(range(16,32))}}
 for subset in ['talos_gcc','talos_clang']:
  ctx['subset']=subset
  for task in ['XA','XO','XV','XM']:
   aa,ap=adapted.sample_queries(ctx,task);ra,rp=reference.sample_queries(ctx,task);assert len(aa)==32 and np.array_equal(aa,ra) and np.array_equal(ap,rp)
   an=adapted.sample_negatives(ctx,task,100,0,aa);rn=reference.sample_negatives(ctx,task,100,0,ra)
   assert np.array_equal(an,rn) and an.shape==(32,99)
   assert np.all(ctx['grp'][an]!=ctx['grp'][aa,None]) and any(len(set(row))<len(row) for row in an)
 assert adapted.POOLS==(100,)
