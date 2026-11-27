"""CPU file-parallel inference using unchanged author Catalog1/FSS hash cores.

Catalog1 consumes the author disassembly's raw basic-block bytes, concatenated
in address order, exactly as IDA_catalog1. FSS imports author graph construction.
No statistical model is trained. Complete per-file outputs are content-keyed.
"""
import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(1024*1024): h.update(chunk)
    return h.hexdigest()


def catalog_bytes(function):
    blocks=function['basic_blocks']
    if set(map(str,function['nodes']))!=set(blocks):
        raise ValueError('Basic block/node coverage mismatch')
    parts=[]
    for address in sorted(blocks,key=int):
        b=blocks[address]
        raw=base64.b64decode(b['b64_bytes'],validate=True)
        if len(raw)!=b['bb_len']:
            raise ValueError('Raw block length mismatch')
        parts.append(raw)
    return b''.join(parts)


def one_file(job):
    source,outdir,method,code_sha=job
    source=Path(source);outdir=Path(outdir)
    settings={'source_sha256':digest(source),'method':method,'code_sha256':code_sha,
              'signature_size':128,'fss_weights':[0,1,1]}
    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
    stem=source.stem; dst=outdir/(stem+'.csv'); marker=outdir/(stem+'.complete.json')
    if marker.exists():
        old=json.loads(marker.read_text())
        if old['fingerprint']==fingerprint and dst.exists() and digest(dst)==old['output_sha256']:
            return dict(old,cached=True)
    start=time.monotonic(); data=json.loads(source.read_text())
    if method=='catalog1':
        from catalog1.catalog_fast import sign
        fields=['path','address','size','catalog_hash_list','time']
    else:
        import functionsimsearch
        from fss_simhasher import construct_flowgraph
        hasher=functionsimsearch.SimHasher(immediate_weight=0,mnem_weight=1,graphlet_weight=1)
        fields=['path','address','num_nodes','branching_nodes','hashes0','hashes1','time']
    tmp=dst.with_suffix('.partial');count=0
    with tmp.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for identity,functions in data.items():
            for address,body in functions.items():
                if address=='arch':continue
                begun=time.monotonic()
                if method=='catalog1':
                    raw=catalog_bytes(body)
                    if len(raw)<4: raise ValueError(f'Short Catalog1 function {identity}:{address}')
                    signature=';'.join(map(str,sign(raw,128)))
                    row=[identity,address,len(raw),signature,time.monotonic()-begun]
                else:
                    graph=construct_flowgraph(body['nodes'],body['edges'],body['instructions'])
                    signature=hasher.calculate_hash(graph)
                    row=[identity,address,graph.size(),graph.number_of_branching_nodes(),signature[0],signature[1],time.monotonic()-begun]
                writer.writerow(row);count+=1
    if not count:raise ValueError(f'No functions: {source}')
    os.replace(tmp,dst)
    result={'fingerprint':fingerprint,'settings':settings,'output_sha256':digest(dst),
            'source':str(source),'output':str(dst),'functions':count,
            'wall_seconds':time.monotonic()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    temp=marker.with_suffix('.partial');temp.write_text(json.dumps(result,indent=2)+'\n');os.replace(temp,marker)
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--method',choices=['catalog1','fss'],required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    if not 1<=a.workers<=8:p.error('workers must be1..8')
    a.output.mkdir(parents=True,exist_ok=True)
    files=sorted(a.input.glob('*_acfg_disasm.json' if a.method=='catalog1' else '*_fss.json'))
    if not files:raise ValueError('No input files')
    # Include the imported hash core and wrapper in cache identity.
    if a.method=='catalog1':
        import catalog1.catalog_fast as impl
        codefiles=[Path(impl.__file__),Path(impl.CATALOG1_LIB_PATH)]
    else:
        import functionsimsearch, fss_simhasher
        codefiles=[Path(functionsimsearch.__file__),Path(fss_simhasher.__file__)]
    code_sha=hashlib.sha256(''.join(digest(x) for x in [Path(__file__)]+codefiles).encode()).hexdigest()
    jobs=[(str(f),str(a.output),a.method,code_sha) for f in files];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        results=[]
        for i,result in enumerate(pool.map(one_file,jobs,chunksize=1)):
            results.append(result)
            if i%25==0:print(json.dumps({'done':i+1,'total':len(files),'functions':sum(x['functions'] for x in results),'elapsed_seconds':time.monotonic()-start}),flush=True)
    merged=a.output/'features.csv.partial'
    seen=set()
    with merged.open('w',newline='') as dst:
        writer=csv.writer(dst);header=False
        for result in results:
            with Path(result['output']).open() as src:
                reader=csv.reader(src);fields=next(reader)
                if not header:writer.writerow(fields);header=True
                for row in reader:
                    key=tuple(row[:2])
                    if key in seen:raise ValueError(f'Duplicate function identity: {key}')
                    seen.add(key);writer.writerow(row)
    os.replace(merged,a.output/'features.csv')
    summary={'method':a.method,'files':len(files),'functions':len(seen),'workers':a.workers,
             'wall_seconds':time.monotonic()-start,'output_sha256':digest(a.output/'features.csv'),
             'jobs':results}
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='jobs'},indent=2),flush=True)


if __name__=='__main__':main()
