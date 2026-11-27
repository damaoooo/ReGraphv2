"""Index existing fresh author signatures without recomputing or training."""
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from compiler_subset.native import Catalog
from compiler_subset.score_shared import sha

def main():
 p=argparse.ArgumentParser();p.add_argument('--functions',required=True);p.add_argument('--source',required=True);p.add_argument('--method',choices=['fss','catalog1'],required=True);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'complete.json').exists():
  old=json.loads((out/'complete.json').read_text())
  if old['source_sha256']!=sha(a.source) or old['function_list_sha256']!=sha(a.functions) or old['method']!=a.method:raise ValueError('Completed signature provenance differs')
  if not all(sha(out/name)==digest for name,digest in old['outputs'].items()):raise ValueError('Cached signature output changed')
  print('Verified existing signature cache',out,flush=True);return
 start=time.monotonic();f=pd.read_csv(a.functions);raw=pd.read_csv(a.source,dtype=str);raw=raw.set_index(['path','address'],verify_integrity=True);aligned=raw.loc[pd.MultiIndex.from_frame(f[['idb_path','fva']])]
 if a.method=='fss':np.save(out/'fss.npy',aligned[['hashes0','hashes1']].to_numpy(dtype=np.uint64))
 else:
  signatures=[[int(x) for x in s.split(';')] for s in aligned.catalog_hash_list]
  for s,ints in zip(aligned.catalog_hash_list,signatures):
   if s!=';'.join(map(str,ints)):raise ValueError('Noncanonical author token: cannot assume integer set equivalence')
  catalog=Catalog(signatures)
  for name in ['offsets','values','token_offsets','tokens','inv_offsets','inv_rows']:np.save(out/(name+'.npy'),getattr(catalog,name))
 f.to_csv(out/'functions.csv',index=False)
 result={'method':a.method,'functions':len(f),'source':str(Path(a.source).resolve()),'source_sha256':sha(a.source),'function_list_sha256':sha(a.functions),'seconds':time.monotonic()-start,'outputs':{x.name:sha(x) for x in out.iterdir() if x.is_file()},'semantics':'author set Jaccard' if a.method=='catalog1' else 'author 128-bit Hamming'}
 (out/'complete.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
