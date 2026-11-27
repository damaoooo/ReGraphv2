"""Bounded CPU/normal-license extraction; original fresh databases never opened for writing."""
import argparse,json,os,sys,time,hashlib,subprocess,uuid
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from rell.ida import digest,code_digest

def one(c):
 c=dict(c,extension_source_sha256={name:digest(ROOT/'compiler_subset'/name) for name in ['extract.py','ida_worker.py']});directory=Path(c['job']);directory.mkdir(parents=True,exist_ok=True);marker=directory/'complete.json'
 if marker.exists():
  old=json.loads(marker.read_text())
  if old['settings']==c and all(digest(p)==h for p,h in old['result']['output_sha256'].items()):return {'status':'cached','idb_path':c['idb_path']}
 attempt=directory/('attempt-'+uuid.uuid4().hex[:12]);attempt.mkdir();db=attempt/'fresh.i64'
 subprocess.run(['cp','--reflink=auto',c['source_database'],str(db)],check=True)
 config=dict(c,database=str(db),output=str(attempt/'outputs'),result=str(attempt/'result.json'));config['database_copy_sha256']=digest(db)
 cfg=attempt/'config.json';cfg.write_text(json.dumps(config,indent=2))
 env=dict(os.environ,IDADIR=str(Path.home()/'ida-pro-9.4'),PYTHONPATH=str(Path.home()/'ida-pro-9.4/idalib/python'),LD_LIBRARY_PATH=str(ROOT/'artifacts/vendor/capstone-3.0.4')+':'+os.environ.get('LD_LIBRARY_PATH',''),CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='void',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 with (attempt/'worker.log').open('w') as log:
  proc=subprocess.run([str(ROOT/'.venv/bin/python'),str(ROOT/'compiler_subset/ida_worker.py'),str(cfg)],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
 result=json.loads((attempt/'result.json').read_text()) if (attempt/'result.json').exists() else {'status':'failed','error':'missing worker result'}
 if proc.returncode==0 and result['status']=='complete':
  tmp=marker.with_suffix('.partial');tmp.write_text(json.dumps({'settings':c,'result':result,'copied_database_sha256':config['database_copy_sha256']},indent=2));tmp.replace(marker)
 return {'idb_path':c['idb_path'],'variant':c['variant'],'attempt':str(attempt),**result}

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int);p.add_argument('--output',required=True);a=p.parse_args();jobs=json.loads(Path(a.manifest).read_text());jobs=jobs[:a.limit] if a.limit else jobs;results=[];start=time.monotonic()
 with ThreadPoolExecutor(max_workers=a.workers) as ex:
  pending={ex.submit(one,j):j for j in jobs}
  for f in as_completed(pending):
   try:r=f.result()
   except Exception as e:r={'status':'failed','error':repr(e),'idb_path':pending[f]['idb_path']}
   results.append(r);print(json.dumps({'done':len(results),'total':len(jobs),'status':r['status'],'variant':pending[f]['variant'],'idb_path':r['idb_path'],'seconds':time.monotonic()-start}),flush=True)
 Path(a.output).write_text(json.dumps({'seconds':time.monotonic()-start,'jobs':results},indent=2));sys.exit(any(r['status'] not in ['complete','cached'] for r in results))
if __name__=='__main__':main()
