"""Audit inference-only additions and link fresh raw features for unchanged preprocessors."""
import json,os,csv
from pathlib import Path
import pandas as pd
from compiler_subset.score_shared import sha

def main():
 root=Path.cwd();jobs=json.loads(Path('artifacts/compiler_subset/missing_features_manifest.json').read_text());reject=[];proof=[]
 for variant in ['Oc','O3']:
  dest=root/'runs/compiler_subset'/('extra_'+variant);dest.mkdir(exist_ok=True)
  for kind in ['disasm','fss']:(dest/kind).mkdir(exist_ok=True)
  with (dest/'catalog.csv').open('w') as dst:
   writer=csv.writer(dst);header=False
   for job in jobs:
    if job['variant']!=variant:continue
    marker=Path(job['job'])/'complete.json';data=json.loads(marker.read_text());assert data['result']['status']=='complete'
    for key in ['binary_sha256','functions','author_code_sha256']:
     if data['settings'][key]!=job[key]:raise ValueError('Extraction provenance mismatch')
    proof.append({'marker':str(marker),'sha256':sha(marker)})
    for name,digest in data['result']['output_sha256'].items():
     file=Path(name)
     if sha(file)!=digest:raise ValueError('Fresh output hash mismatch')
     if file.name.endswith('_acfg_disasm.json') or file.name.endswith('_fss.json'):
      kind='disasm' if file.name.endswith('_acfg_disasm.json') else 'fss';link=dest/kind/(Path(job['job']).name+'_'+file.name)
      if link.exists() and link.resolve()!=file.resolve():raise ValueError('Existing raw feature link points to a different attempt')
      if not link.exists():link.symlink_to(os.path.relpath(file,link.parent))
      body=json.loads(file.read_text())[job['idb_path']]
      if kind=='disasm':
       for ea,b in body.items():
        if ea=='arch':continue
        if not b['nodes']:reject.append((variant,job['idb_path'],ea,'empty_graph'))
     elif file.name=='catalog1_128.csv':
      with file.open() as src:
       reader=csv.reader(src);fields=next(reader)
       if not header:writer.writerow(fields);header=True
       for row in reader:
        if int(row[2])<4 and 'min_function_size_error' in row[3]:reject.append((variant,row[0],row[1],'catalog_bytes_lt4'))
        else:writer.writerow(row)
 common=pd.read_parquet('runs/compiler_subset/coverage/exact_common_keys.parquet');exclude=set()
 for variant in ['Oc','O3']:
  inventory=pd.read_parquet('runs/compiler_subset/coverage/'+variant+'_inventory.parquet');inventory['idb_path']='IDBs/Dataset-1/'+inventory.bin+'.i64';lookup={(r.idb_path,r.exact_fva):r.full_pool_index for r in inventory.itertuples() if r.identity_status=='accepted_exact'}
  for v,b,ea,reason in reject:
   if v==variant:exclude.add(lookup[(b,ea)])
 final=common[~common.full_pool_index.isin(exclude)];final.to_parquet('runs/compiler_subset/coverage/final_feature_common_keys.parquet',index=False)
 for variant in ['Oc','O3']:
  inventory=pd.read_parquet('runs/compiler_subset/coverage/'+variant+'_inventory.parquet').set_index('full_pool_index');selected=inventory.loc[final.full_pool_index]
  pd.DataFrame({'full_pool_index':final.full_pool_index.to_numpy(),'idb_path':('IDBs/Dataset-1/'+selected.bin+'.i64').to_numpy(),'fva':selected.exact_fva.to_numpy()}).to_csv('runs/compiler_subset/'+variant+'_functions.csv',index=False)
 Path('reports/compiler_subset/FEATURE_COVERAGE.json').write_text(json.dumps({'provisional':len(common),'final':len(final),'excluded_ids':sorted(exclude),'rejections':reject,'proof':proof,'key_sha256':sha('runs/compiler_subset/coverage/final_feature_common_keys.parquet'),'status':'raw extraction verified; neural preprocessing and FSS hash validation required before requesting matched candidates'},indent=2)+'\n')
 print('final raw eligibility',len(final),'rejected',len(exclude),flush=True)
if __name__=='__main__':main()
