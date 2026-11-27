"""Extract only missing extension functions from a COPY of a verified fresh IDA9.4 DB."""
import json,os,sys,time,resource,traceback,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main(path):
 c=json.loads(Path(path).read_text());out=Path(c['output']);out.mkdir(exist_ok=True);start=time.monotonic();opened=False;r={'status':'failed'}
 resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3));os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['NVIDIA_VISIBLE_DEVICES']='void'
 import idapro,idaapi
 sys.path.insert(0,str(ROOT))
 from rell.ida_worker import load
 from rell.ida import code_digest,digest
 from rell.ida_identity import map_elf_identities
 try:
  if code_digest()!=c['author_code_sha256']:raise ValueError('Author extractor code changed')
  if digest(c['binary'])!=c['binary_sha256']:raise ValueError('Binary changed')
  if idapro.open_database(c['database'],False)!=0:raise RuntimeError('Fresh IDB open failed')
  opened=True;version=idapro.get_library_version();assert list(version)[:2]==[9,4]
  identities=map_elf_identities(c['binary'],c['identity_path'],c['variant'])
  for ea,name in c['functions'].items():
   if identities['accepted'].get(ea)!=name:raise ValueError('Exact identity mismatch: '+ea)
  fvas=[int(x,16) for x in c['functions']];key=c['idb_path']
  load('IDA_scripts/IDA_acfg_disasm/IDA_acfg_disasm.py').run_acfg_disasm(key,fvas,str(out))
  load('Models/functionsimsearch/IDA_fss/IDA_fss.py').run_fss(key,fvas,str(out),True)
  # Preserve author's explicit short-function sentinel. Exclude unsupported hashes from fair common pool later; never count as a hash.
  load('Models/Catalog1/IDA_catalog1.py').run_catalog1(key,fvas,128,str(out/'catalog1_128.csv'))
  import csv
  expected=set(c['functions'])
  for file in out.glob('*.json'):
   data=json.loads(file.read_text())[key];actual=set(data)-{'arch'}
   if actual!=expected:raise ValueError('Partial feature extraction: '+str(file))
  with (out/'catalog1_128.csv').open() as f:rows=list(csv.DictReader(f))
  if {x['address'] for x in rows}!=expected:raise ValueError('Partial Catalog1 extraction')
  r.update(status='complete',ida_version=list(version),functions=len(fvas),short_catalog_functions=[x['address'] for x in rows if int(x['size'])<4 and 'min_function_size_error' in x['catalog_hash_list']],output_sha256={str(x):digest(x) for x in out.iterdir() if x.is_file()})
 except BaseException as e:r['error']=repr(e);traceback.print_exc()
 finally:
  if opened:idapro.close_database(False)
  r.update(seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(c['result']).write_text(json.dumps(r,indent=2))
 return 0 if r['status']=='complete' else 1
if __name__=='__main__':sys.exit(main(sys.argv[1]))
