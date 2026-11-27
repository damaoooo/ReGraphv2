"""Finalize a common inference pool only after all fresh feature gates succeed."""
import csv,json
from pathlib import Path
import numpy as np
import pandas as pd
from compiler_subset.score_shared import sha

def main():
 common=pd.read_parquet('runs/compiler_subset/coverage/final_feature_common_keys.parquet');bad=set();proof={};frames={}
 for variant in ['Oc','O3']:
  root=Path('runs/compiler_subset/extra_'+variant);meta=json.loads((root/'preprocessing_complete.json').read_text());hashed=json.loads((root/'fss_hashed/summary.json').read_text())
  for name,digest in meta['outputs'].items():assert sha(root/name)==digest
  assert sha(root/'fss_hashed/features.csv')==hashed['output_sha256']
  graphs=json.loads((root/'graph_func_dict_opc_200.json').read_text());functions=pd.read_csv('runs/compiler_subset/'+variant+'_functions.csv');frames[variant]=functions
  for r in functions.itertuples():
   g=graphs[r.idb_path][r.fva];parts=g['opc'].split('::');nodes=int(g['graph'].split('::')[-1]);rows=int(parts[-2]);cols=int(parts[-1]);assert cols==200
   if nodes<1 or rows!=nodes or (not parts[0] and nodes!=200):bad.add(int(r.full_pool_index))
  del graphs
  proof[variant]={'preprocessing_sha256':sha(root/'preprocessing_complete.json'),'fss_sha256':sha(root/'fss_hashed/summary.json')}
  for method,extra in [('fss',root/'fss_hashed/features.csv'),('catalog1',root/'catalog.csv')]:
   original=Path('runs/fresh')/variant/('formal_'+method+'_features/features.csv');assert sha(original)==json.loads((original.parent/'summary.json').read_text())['output_sha256'];output=root/(method+'_all.csv');seen=set()
   with output.open('w') as dst:
    writer=csv.writer(dst);header=None
    for source in [original,extra]:
     with source.open() as src:
      reader=csv.reader(src);fields=next(reader)
      if header is None:header=fields;writer.writerow(fields)
      assert header==fields
      for row in reader:
       key=tuple(row[:2])
       if key in seen:raise ValueError('Selected/addition overlap '+str(key))
       seen.add(key);writer.writerow(row)
   # Every eligible exact function must exist in both signature tables.
   for r in functions.itertuples():
    if (r.idb_path,r.fva) not in seen:raise ValueError('Incomplete signature output for eligible function '+str((variant,method,r.idb_path,r.fva)))
   proof[variant][method]={'existing_sha256':sha(original),'addition_sha256':sha(extra),'merged_sha256':sha(output)}
 final=common[~common.full_pool_index.isin(bad)].copy();path=Path('runs/compiler_subset/coverage/verified_common_keys.parquet')
 if path.exists():raise ValueError('Verified pool already exists; cannot silently change')
 final.to_parquet(path,index=False);np.save(path.with_name('verified_common_rows.npy'),final.full_pool_index.to_numpy(dtype=np.uint32))
 for variant,functions in frames.items():functions[functions.full_pool_index.isin(final.full_pool_index)].to_csv('runs/compiler_subset/'+variant+'_verified_functions.csv',index=False)
 Path('reports/compiler_subset/VERIFIED_COMMON_POOL.json').write_text(json.dumps({'functions':len(final),'excluded_after_raw_gates':sorted(bad),'reason':'unsupported empty opcode matrix or incomplete signature coverage','keys_sha256':sha(path),'row_ids_sha256':sha(path.with_name('verified_common_rows.npy')),'proof':proof,'scope':'eligibility restricted before resampling; matched ReLL rerun required'},indent=2)+'\n');print('VERIFIED_COMMON_POOL',len(final),'additional exclusions',len(bad),flush=True)
if __name__=='__main__':main()
