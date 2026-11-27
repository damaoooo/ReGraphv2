"""Audit complete matched cells against immutable lists and saved ranks; no scoring."""
import json
from pathlib import Path
import numpy as np
from compiler_subset.metrics import metrics
from compiler_subset.score_shared import sha

def main():
 candidate=Path('runs/compiler_subset/coverage/catalog_eligible_candidates_path.txt').read_text().strip()
 candidate=Path(candidate);root=Path('runs/compiler_subset')/candidate.name
 checked=[]
 for p in sorted(root.glob('*/*/*/*/complete.json')):
  d=json.loads(p.read_text());r=np.load(p.parent/'ranks.npy')
  subset=candidate/d['subset'];manifest=subset/'MANIFEST.json'
  assert d['pool_size']==100
  assert sha(manifest)==d['identity']['candidate_manifest_sha256']
  assert sha(p.parent/'ranks.npy')==d['ranks_sha256']
  assert len(r)==d['queries']==len(np.load(subset/d['task']/'anchors.npy',mmap_mode='r'))
  for key,value in metrics(r,100).items():
   if key in d:assert value==d[key],(p,key,value,d[key])
  checked.append(str(p))
 report={'candidate_instance':candidate.name,'complete_cells':len(checked),'expected_baseline_cells':96,'pool':100,'rank_hashes':True,'metrics_recomputed':True,'full_frozen_query_counts':True,'candidate_manifest_hashes':True,'artifacts':checked}
 Path('reports/compiler_subset/MATCHED_VERIFIED.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='artifacts'}))
if __name__=='__main__':main()
