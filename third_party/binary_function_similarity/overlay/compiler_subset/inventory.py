"""Extend coverage from author-filtered flowcharts to all verified fresh functions."""
import json,hashlib,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

def job(args):
 variant,bin_name,names=args
 directory=Path('data/ida/fresh')/variant/hashlib.sha256(('IDBs/Dataset-1/'+bin_name+'.i64').encode()).hexdigest()[:20]
 proof=json.loads((directory/'complete.json').read_text()); outputs={Path(p).name:Path(p) for p in proof['outputs']}
 identity=json.loads(outputs['identity.json'].read_text());functions={r['fva']:r for r in json.loads(outputs['functions.json'].read_text())}
 accepted={name:ea for ea,name in identity['accepted'].items()};records={}
 wanted=set(names)
 for r in identity['records']:
  if r['name'] in wanted:records.setdefault(r['name'],[]).append(r['status'])
 result=[]
 for name in names:
  ea=accepted.get(name);f=functions.get(ea)
  result.append((bin_name,name,ea,f['bb_num'] if f else None,'accepted_exact' if f else '|'.join(records.get(name,['no_elf_identity']))))
 return result

def main():
 out=Path('runs/compiler_subset/coverage');pool=pd.read_parquet(out/'identities.parquet');report={}
 for v in ['Oc','O3']:
  tasks=[(v,b,g.function_name.tolist()) for b,g in pool.groupby('bin',sort=False)]
  rows=[]
  with ProcessPoolExecutor(max_workers=4) as workers:
   for r in workers.map(job,tasks,chunksize=1):rows.extend(r)
  df=pd.DataFrame(rows,columns=['bin','function_name','exact_fva','bb_num_all','identity_status']);assert not df.duplicated(['bin','function_name']).any()
  mapped=pd.read_parquet(out/(v+'_mapping.parquet')).merge(df,on=['bin','function_name'],validate='one_to_one');mapped.to_parquet(out/(v+'_inventory.parquet'),index=False)
  report[v]={'rows':len(mapped),'exact_identity':int(mapped.exact_fva.notna().sum()),'identity_failure_reasons':mapped.loc[mapped.exact_fva.isna(),'identity_status'].value_counts().to_dict(),'small_but_exact':int((mapped.bb_num_all<5).sum()),'need_new_features':int((~mapped.selected & mapped.exact_fva.notna()).sum())}
  (out/'inventory.json').write_text(json.dumps(report,indent=2)+'\n');print(v,report[v],flush=True)
if __name__=='__main__':main()
