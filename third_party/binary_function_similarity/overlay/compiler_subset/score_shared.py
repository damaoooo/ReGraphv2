"""Read-only immutable shared-candidate scoring: CPU, full MRR, no resampling."""
import argparse,json,hashlib,time,sys,resource
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from compiler_subset.metrics import metrics,validate_candidates
from compiler_subset.native import Catalog,fss_ranks

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def verify_shared(directory,cache):
 directory=Path(directory);m=directory/'MANIFEST.json'
 if directory.name.endswith('.partial') or not m.exists():raise ValueError('Candidate set not atomically published')
 d=json.loads(m.read_text());protocol=d.get('protocol',{})
 if not d.get('complete') or protocol.get('name')!='cpu_seed42_v1':raise ValueError('Only approved CPU protocol accepted; old CUDA exports superseded')
 if protocol.get('max_queries')!=100000 or protocol.get('seed')!=42 or protocol.get('pool_sizes') not in ([100],[100,10000]) or protocol.get('negatives_with_replacement') is not True or d.get('env',{}).get('torch_imported') is not False:raise ValueError('CPU sampler contract mismatch')
 if not (directory.parent/'PUBLISHED.json').exists():raise ValueError('CPU candidates not yet tested/published')
 if any(Path(k).is_absolute() or '..' in Path(k).parts for k in d['files']):raise ValueError('Unsafe candidate filename')
 fingerprint=sha(m);publication=json.loads((directory.parent/'PUBLISHED.json').read_text())
 if publication.get('protocol')!='cpu_seed42_v1' or publication.get('subsets',{}).get(d['subset'],{}).get('manifest_sha256')!=fingerprint or publication['subsets'][d['subset']].get('tests')!='PASS':raise ValueError('Publication proof mismatch')
 stats={k:[(directory/k).stat().st_size,(directory/k).stat().st_mtime_ns] for k in d['files']}
 if cache.exists():
  old=json.loads(cache.read_text())
  if old['manifest_sha256']==fingerprint and old['stats']==stats:return d,fingerprint
 for name,entry in d['files'].items():
  f=directory/name
  if f.stat().st_size!=entry['bytes'] or sha(f)!=entry['sha256']:raise ValueError('Candidate hash mismatch: '+name)
  if f.suffix=='.npy':
   a=np.load(f,mmap_mode='r');assert list(a.shape)==entry['shape'] and str(a.dtype)==entry['dtype']
 cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps({'manifest_sha256':fingerprint,'stats':stats}));return d,fingerprint

def vector_ranks(vectors,a,p,n,columns=512):
 count=np.zeros(len(a),dtype=np.int32);q=vectors[a]
 for begin in range(0,n.shape[1],columns):
  candidates=np.concatenate([p[:,None],n[:,begin:begin+columns]],axis=1)
  # Same fp32 contraction for positive/negative; no bf16 conversion or tie tolerance.
  scores=np.einsum('bd,bkd->bk',q,vectors[candidates],dtype=np.float32)
  if not np.isfinite(scores).all():raise ValueError('Nonfinite vector score')
  count+=np.sum(scores[:,1:]>scores[:,:1],axis=1,dtype=np.int32)
 return count+1

def validate_task(parsed,task,a,p):
 if '_task_arrays' not in parsed.attrs:
  parsed.attrs['_task_arrays']=(parsed.arch.str.replace(r'\d+$','',regex=True).to_numpy(),parsed.arch.map({'arm32':32,'arm64':64,'mips32':32,'mips64':64,'x86':32,'x64':64}).to_numpy(),parsed.ver.to_numpy(),parsed.opt.to_numpy())
 arch,bits,ver,opt=parsed.attrs['_task_arrays']
 same_arch=(arch[a]==arch[p])&(bits[a]==bits[p])
 if task=='XA':valid=(arch[a]!=arch[p])&(bits[a]!=bits[p])&(ver[a]==ver[p])&(opt[a]==opt[p])
 elif task=='XO':valid=same_arch&(ver[a]==ver[p])&(opt[a]!=opt[p])
 elif task=='XV':valid=same_arch&(ver[a]!=ver[p])&(opt[a]!=opt[p])
 elif task=='XM':valid=a!=p
 else:raise ValueError('Unknown task')
 if not np.all(valid):raise ValueError('Positive violates task '+task)

def main():
 p=argparse.ArgumentParser();p.add_argument('--candidates',required=True);p.add_argument('--keys',required=True);p.add_argument('--method',choices=['s2v','fss','catalog1'],required=True);p.add_argument('--features',required=True);p.add_argument('--output',required=True);p.add_argument('--threads',type=int,default=4);p.add_argument('--pools',type=int,nargs='+',choices=[100],default=[100]);p.add_argument('--tasks',nargs='+',default=['XA','XO','XV','XM']);a=p.parse_args()
 candidate=Path(a.candidates);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);d,mhash=verify_shared(candidate,out/'candidate_verified.json')
 keys=pd.read_parquet(a.keys);assert sha(a.keys)==d['inputs']['keys']['sha256'];parsed=keys.bin.str.extract(r'^(?P<proj>[^/]+)/(?P<arch>[a-z]+\d+)-(?P<comp>gcc|clang)-(?P<ver>[\d.]+)-(?P<opt>O[0-3s])_(?P<lib>.+)$');groups=pd.factorize(parsed.proj+'\0'+parsed.lib+'\0'+keys.function_name)[0]
 assert np.array_equal(keys.row.to_numpy(),np.arange(len(keys))) and not keys[['bin','function_name']].duplicated().any() and not parsed.isna().any().any()
 pool=np.load(candidate/'pool_rows.npy');assert (parsed.comp.iloc[pool]==d['subset'].removeprefix('talos_')).all();eligible=np.zeros(len(keys),dtype=bool);eligible[pool]=True
 f=Path(a.features);feature_meta=json.loads((f/'complete.json').read_text());functions=pd.read_csv(f/'functions.csv');
 if sha(f/'functions.csv')!=feature_meta['function_list_sha256']:raise ValueError('Function row mapping changed')
 assert not functions.full_pool_index.duplicated().any()
 for filename,expected in feature_meta.get('outputs',{}).items():
  if sha(f/filename)!=expected:raise ValueError('Feature hash mismatch: '+filename)
 if a.method=='s2v' and sha(f/'embeddings.npy')!=feature_meta['embedding_sha256']:raise ValueError('Embedding hash mismatch')
 index=np.full(len(keys),-1,dtype=np.int64);index[functions.full_pool_index.to_numpy()]=np.arange(len(functions));
 if np.any(index[pool]<0):raise ValueError('Incomplete frozen candidate coverage; no queries or negatives may be dropped')
 if a.method=='s2v':features=np.load(f/'embeddings.npy',mmap_mode='r')
 elif a.method=='fss':features=np.load(f/'fss.npy',mmap_mode='r')
 else:
  features=Catalog.__new__(Catalog)
  for name in ['offsets','values','token_offsets','tokens','inv_offsets','inv_rows']:setattr(features,name,np.load(f/(name+'.npy'),mmap_mode='r'))
 identity={'candidate_manifest_sha256':mhash,'feature_manifest_sha256':sha(f/'complete.json'),'method':a.method,'source_sha256':{name:sha(Path(__file__).with_name(name)) for name in ['score_shared.py','metrics.py','native.py']},'native_source_sha256':sha(Path(__file__).with_name('exact_ranks.cpp')),'metrics':'Recall@1/full MRR, strict positive-favoring ties; replacement occurrences retained'}
 for task in a.tasks:
  anchors=np.load(candidate/task/'anchors.npy');positive=np.load(candidate/task/'positives.npy');assert len(np.unique(anchors))==len(anchors)
  validate_task(parsed,task,anchors,positive)
  for size in a.pools:
   target=out/f'{task}_p{size}';target.mkdir(exist_ok=True);marker=target/'complete.json'
   if marker.exists():
    previous=json.loads(marker.read_text())
    if previous['identity']!=identity or sha(target/'ranks.npy')!=previous['ranks_sha256']:raise ValueError('Completed scoring provenance changed')
    continue
   files=sorted((candidate/task).glob(f'neg_p{size}_*.npy'));summary=json.loads((candidate/'summary.json').read_text());assert len(files)==summary['tasks'][task]['pools'][str(size)]['neg_files'] and len(anchors)==summary['tasks'][task]['queries']
   assert files==[candidate/task/f'neg_p{size}_{i:03d}.npy' for i in range(len(files))]
   progress=target/'progress.json';done=0;prior_seconds=0
   if progress.exists():
    state=json.loads(progress.read_text())
    if state['identity']!=identity:raise ValueError('Partial scoring provenance changed')
    done=state['done'];prior_seconds=state['seconds']
   rank_path=target/'ranks.partial.npy'
   if progress.exists() and not rank_path.exists() and (target/'ranks.npy').exists():
    if done!=len(anchors):raise ValueError('Final rank file exists at incomplete progress boundary')
    rank_path=target/'ranks.npy'
   result=np.lib.format.open_memmap(rank_path,mode='r+' if progress.exists() else 'w+',dtype=np.int32,shape=(len(anchors),));assert result.shape==(len(anchors),) and result.dtype==np.int32;offset=0;start=time.monotonic()
   for file in files:
    negative=np.load(file,mmap_mode='r');assert negative.shape[1]==size-1
    if offset+len(negative)<=done:offset+=len(negative);continue
    if offset!=done:raise ValueError('Resume boundary mismatch')
    for begin in range(0,len(negative),32):
     end=min(begin+32,len(negative));aa=anchors[offset+begin:offset+end];pp=positive[offset+begin:offset+end];nn=negative[begin:end]
     validate_candidates(aa,pp,nn,groups,eligible);ai=index[aa];pi=index[pp];ni=index[nn]
     if a.method=='s2v':r=vector_ranks(features,ai,pi,ni)
     elif a.method=='fss':r=fss_ranks(features,ai,pi,ni,a.threads)
     else:r=features.ranks(ai,pi,ni,a.threads)
     result[offset+begin:offset+end]=r
    offset+=len(negative);result.flush();done=offset;temp=progress.with_suffix('.partial');temp.write_text(json.dumps({'identity':identity,'done':done,'seconds':prior_seconds+time.monotonic()-start}));temp.replace(progress);print(json.dumps({'task':task,'pool':size,'done':offset,'total':len(anchors),'seconds':time.monotonic()-start}),flush=True)
   assert offset==len(anchors);r=metrics(result,size);rank_path.replace(target/'ranks.npy');r.update(identity=identity,task=task,subset=d['subset'],method=a.method,seconds=prior_seconds+time.monotonic()-start,requested_native_threads=a.threads,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,ranks_sha256=sha(target/'ranks.npy'),protocol='authorized compiler-subset extension; not author protocol or inline ablation');marker.write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
