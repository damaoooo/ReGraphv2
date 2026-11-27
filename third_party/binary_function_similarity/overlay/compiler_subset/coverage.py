"""Exact identity inventory for the separately authorized compiler extension."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import pandas as pd

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def key_index(frame):
 return pd.MultiIndex.from_arrays([frame.idb_path.str.removeprefix('IDBs/Dataset-1/').str.removesuffix('.i64'),frame.func_name])

def main():
 p=argparse.ArgumentParser();p.add_argument('--keys',required=True);p.add_argument('--indices',required=True);p.add_argument('--output',default='runs/compiler_subset/coverage');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 keys=pd.read_parquet(a.keys);ids=np.load(a.indices);pool=keys.iloc[ids][['bin','function_name']].copy();pool.insert(0,'full_pool_index',ids)
 idx=pd.MultiIndex.from_frame(pool[['bin','function_name']]);assert not idx.has_duplicates
 pool.to_parquet(out/'identities.parquet',index=False)
 report={'at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'identity':'exact bin,mangled_function_name','pool_rows':len(pool),'keys_sha256':digest(a.keys),'indices_sha256':digest(a.indices),'variants':{}}
 for variant in ['original','Oc','O3']:
  selected=pd.read_csv(f'runs/fresh/{variant}/protocol/testing_Dataset-1.csv',usecols=['idb_path','fva','func_name'],dtype=str);si=key_index(selected);assert not si.has_duplicates
  loc=si.get_indexer(idx);covered=loc>=0
  mapped=pool.copy();mapped['selected']=covered;mapped['selected_fva']=[selected.fva.iloc[i] if i>=0 else None for i in loc]
  full=Path('data/ida/fresh')/variant/('flowchart.csv' if variant=='original' else 'flowchart_mapped.csv')
  found=np.zeros(len(pool),dtype=np.int32);fva=np.empty(len(pool),dtype=object);fva[:]=None;bb=np.zeros(len(pool),dtype=np.int32)
  for chunk in pd.read_csv(full,usecols=['idb_path','fva','func_name','bb_num'],dtype={'idb_path':str,'fva':str,'func_name':str},chunksize=100000):
   positions=idx.get_indexer(key_index(chunk));ok=positions>=0;pos=positions[ok];np.add.at(found,pos,1)
   fva[pos]=chunk.loc[ok,'fva'].to_numpy();bb[pos]=chunk.loc[ok,'bb_num'].to_numpy()
  mapped['full_flowchart_matches']=found;mapped['fresh_fva']=fva;mapped['fresh_bb_num']=bb;mapped.to_parquet(out/(variant+'_mapping.parquet'),index=False)
  d={'selected_coverage':int(covered.sum()),'selected_missing':int((~covered).sum()),'full_exact_unique':int((found==1).sum()),'full_absent':int((found==0).sum()),'full_ambiguous':int((found>1).sum()),'missing_selected_but_exact_fresh':int(((~covered)&(found==1)).sum()),'missing_with_min5bb':int(((~covered)&(found==1)&(bb>=5)).sum())}
  report['variants'][variant]=d;(out/'coverage.json').write_text(json.dumps(report,indent=2)+'\n');print(variant,d,flush=True)
 print('complete',flush=True)
if __name__=='__main__':main()
