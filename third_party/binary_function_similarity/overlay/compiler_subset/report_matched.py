"""Separate matched-pool comparison; never blend full-pool/historical scores."""
import json,csv
import numpy as np
from compiler_subset.metrics import metrics
from pathlib import Path
from compiler_subset.score_shared import sha

def main():
 rows=[]
 for root in sorted(Path('runs/compiler_subset').glob('cpu_seed42_v1_matched_*')):
  if (root/'SUPERSEDED.json').exists():continue
  for p in sorted(root.glob('*/*/*/*/complete.json')):
   d=json.loads(p.read_text());assert sha(p.parent/'ranks.npy')==d['ranks_sha256']
   rows.append({'candidate_instance':root.name,'variant':p.parts[-5],'method':d['method'],'subset':d['subset'],'task':d['task'],'pool':d['pool_size'],'queries':d['queries'],'Recall_at_1':d['Recall_at_1'],'MRR_full':d['MRR_full'],'manifest_sha256':d['identity']['candidate_manifest_sha256'],'artifact':str(p)})
  for p in sorted((root/'rell_scores/rell_oc_cpu').glob('talos_*/results.json')):
   data=json.loads(p.read_text());manifest=json.loads((p.parent/'MANIFEST.json').read_text())
   for name,entry in manifest['files'].items():assert sha(p.parent/name)==entry['sha256']
   for task,d in data['tasks'].items():
    ranks=np.load(p.parent/task/'rank_p100.npy');r=metrics(ranks,100);assert len(ranks)==d['queries'];rows.append({'candidate_instance':root.name,'variant':'Oc IR','method':'ReLL CPU fp32','subset':data['subset'],'task':task,'pool':100,'queries':d['queries'],'Recall_at_1':r['Recall_at_1'],'MRR_full':r['MRR_full'],'manifest_sha256':manifest['lists_manifest_sha256'],'artifact':str(p)})
 out=Path('reports/compiler_subset');(out/'matched_results.json').write_text(json.dumps({'protocol':'cpu_seed42_v1_matched','rows':rows},indent=2)+'\n')
 if rows:
  with (out/'matched_results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 text='# Matched Pool100 compiler-subset evaluation\n\nEvaluation only; existing checkpoints/embeddings. Pool restricted to verified exact identities and valid features **before** frozen CPU sampling. No query or negative removed after sampling. Replacement occurrences count; ties favor the positive; full MRR without cutoff. Separate from original full-pool results and author protocol. Compiler subsets are not a causal inline ablation. Pool10000 cancelled.\n\n'
 text+=f"Completed baseline cells: {sum(r['method']!='ReLL CPU fp32' for r in rows)}/96 (four methods, three variants, eight compiler/task combinations). ReLL comparison cells: {sum(r['method']=='ReLL CPU fp32' for r in rows)}/8. Asm2vec remains pending its independent training.\n\n"
 text+='|Variant|Method|Compiler|Task|Queries|Recall@1 (%)|Full MRR (%)|\n|---|---|---|---|---:|---:|---:|\n'
 for r in rows:text+='|{variant}|{method}|{subset}|{task}|{queries}|{r1:.4f}|{mrr:.4f}|\n'.format(**r,r1=100*r['Recall_at_1'],mrr=100*r['MRR_full'])
 text+='\nOnly completed cells listed; others pending. Exact candidate manifest hashes and artifact paths are in matched_results.csv/json. ReLL uses its frozen normalized embeddings with PyTorch2.10.0 CPU fp32 scoring; this is separate from prior GPU-scored full-pool results. No baseline bf16 conversion. Coverage proof: CATALOG_ELIGIBLE_COMMON_POOL.json. The earlier539806pool was superseded after211short Catalog1 functions were found; its files/results are preserved separately.\n';(out/'MATCHED_RESULTS.md').write_text(text)
if __name__=='__main__':main()
