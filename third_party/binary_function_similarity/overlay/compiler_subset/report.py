"""Publish separate extension tables; never touch author results."""
import json,csv
from pathlib import Path

def main():
 rows=[]
 for p in sorted(Path('runs/compiler_subset/cpu_seed42_v1').glob('*/*/*/*/complete.json')):
  d=json.loads(p.read_text());rows.append({'variant':p.parts[-5],'method':d['method'],'subset':d['subset'],'task':d['task'],'pool':d['pool_size'],'queries':d['queries'],'Recall_at_1':d['Recall_at_1'],'MRR_full':d['MRR_full'],'seconds':d['seconds'],'manifest_sha256':d['identity']['candidate_manifest_sha256'],'artifact':str(p)})
 out=Path('reports/compiler_subset');out.mkdir(exist_ok=True);(out/'results.json').write_text(json.dumps({'protocol':'cpu_seed42_v1','rows':rows},indent=2)+'\n')
 if rows:
  with (out/'results.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 text='# Compiler-subset evaluation extension\n\nExisting models only; CPU baseline inference. Protocol `cpu_seed42_v1`: NumPy seed42, frozen shared candidates, replacement negative occurrences count, positive-favoring ties. Full MRR, no cutoff. Pool includes one positive. Results below are percentages. Separate from author protocol; compiler subsets are not a causal inline ablation. No ReLL score required to evaluate baseline.\n\n'
 text+='|Variant|Method|Compiler|Task|Pool|Queries|Recall@1 (%)|Full MRR (%)|\n|---|---|---|---|---:|---:|---:|---:|\n'
 for r in rows:text+='|{variant}|{method}|{subset}|{task}|{pool}|{queries}|{r1:.4f}|{mrr:.4f}|\n'.format(**r,r1=100*r['Recall_at_1'],mrr=100*r['MRR_full'])
 text+='\nOnly completed, hash-verified cells are listed. Other cells remain pending. Original full550524 pool is not automatically comparable with reoptimized feature coverage; matched lists require a separate export and ReLL rerun. All pending Pool10000 evaluations were cancelled by the user on2026-10-26. Only Pool100 is required; existing candidate files and any historical artifacts are preserved.\n'
 (out/'RESULTS.md').write_text(text)
if __name__=='__main__':main()
