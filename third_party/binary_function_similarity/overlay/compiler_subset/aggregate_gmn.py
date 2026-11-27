"""Merge completed matching score shards only when all frozen queries are covered."""
import json
from pathlib import Path
import numpy as np
from compiler_subset.score_shared import sha
from compiler_subset.metrics import metrics

def aggregate(root,candidates):
 for subset in ['talos_gcc','talos_clang']:
  mhash=sha(candidates/subset/'MANIFEST.json')
  for task in ['XA','XO','XV','XM']:
   q=len(np.load(candidates/subset/task/'anchors.npy'));records=[]
   for marker in (root/'gmn_shards').glob('shard*/'+subset+'/'+task+'/neg_p100_*/complete.json'):
    d=json.loads(marker.read_text());assert d['candidate_manifest_sha256']==mhash
    if sha(marker.parent/'ranks.npy')!=d['ranks_sha256']:raise ValueError('Transferred GMN rank hash mismatch')
    records.append((d,marker.parent/'ranks.npy'))
   records.sort(key=lambda x:x[0]['begin']);position=0;complete=True
   for d,p in records:
    if d['begin']<position:raise ValueError('Overlapping GMN shard query ranges')
    if d['begin']!=position:complete=False;break
    position=d['end']
   if not complete or position!=q:continue
   first=records[0][0]['identity'];assert all(d['identity']==first for d,p in records)
   ranks=np.concatenate([np.load(p) for d,p in records]);assert len(ranks)==q
   out=root/'gmn'/subset/(task+'_p100');out.mkdir(parents=True,exist_ok=True);np.save(out/'ranks.npy',ranks)
   d=metrics(ranks,100);d.update(method='gmn',task=task,subset=subset,identity=dict(first,candidate_manifest_sha256=mhash),seconds=sum(r['seconds'] for r,p in records),timing_semantics='sum of independent shard block elapsed times, not total wall time',ranks_sha256=sha(out/'ranks.npy'))
   (out/'complete.json').write_text(json.dumps(d,indent=2)+'\n')

def main():
 base=Path('runs/compiler_subset')
 original=Path('/artifact/rell/workspace/docs/prev-matched-test/shared_candidates/cpu_seed42_v1')
 aggregate(base/'cpu_seed42_v1/original',original)
 for instance in base.glob('cpu_seed42_v1_matched_*'):
  if (instance/'SUPERSEDED.json').exists():continue
  for variant in ['original','Oc','O3']:
   if (instance/variant/'gmn_shards').exists():aggregate(instance/variant,base/'shared'/instance.name)
if __name__=='__main__':main()
