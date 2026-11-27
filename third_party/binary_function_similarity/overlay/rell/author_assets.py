"""Verify author archives and extract only after SHA256 and path validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import zipfile
import zlib

EXPECTED = {'binaries':'f45edac9a7414c3bef77b271bcba083656e148d08d2da8ed5d667d887af35e46',
            'features':'23a154929ac0600ac5a5893689088f166e1b34fd526f1fc45b6d9cf06ff987f5'}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk:=f.read(4*1024*1024): h.update(chunk)
    return h.hexdigest()


def validate_zip(archive,kind):
    digest=sha256(archive)
    if digest!=EXPECTED[kind]: raise ValueError(f'Author archive digest mismatch: {digest}')
    seen=set()
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            p=PurePosixPath(item.filename)
            if p.is_absolute() or '..' in p.parts or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f'Unsafe ZIP member: {item.filename}')
            if str(p) in seen: raise ValueError('Duplicate ZIP member')
            seen.add(str(p))
    return digest


def file_crc(job):
    path,size,crc=job
    p=Path(path)
    if not p.exists(): return {'path':path,'status':'missing'}
    if p.stat().st_size!=size: return {'path':path,'status':'size_mismatch'}
    actual=0
    with p.open('rb') as f:
        while chunk:=f.read(4*1024*1024): actual=zlib.crc32(chunk,actual)
    return {'path':path,'status':'match' if actual==crc else 'crc_mismatch'}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('kind',choices=['binaries','features']);p.add_argument('archive',type=Path)
    p.add_argument('--original-root',type=Path);p.add_argument('--extract-to',type=Path)
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args(); start=time.monotonic()
    report={'kind':a.kind,'archive':str(a.archive),'sha256':validate_zip(a.archive,a.kind)}
    print('Author SHA256 and all ZIP paths verified',flush=True)
    with zipfile.ZipFile(a.archive) as z:
        files=[x for x in z.infolist() if not x.is_dir()]
        report['files']=len(files);report['expanded_bytes']=sum(x.file_size for x in files)
        if a.original_root:
            projects={p.name:p for split in a.original_root.iterdir() if split.is_dir() for p in split.iterdir() if p.is_dir()}
            jobs=[]
            for m in files:
                rel=PurePosixPath(m.filename).parts
                if len(rel)!=3 or rel[1] not in projects: raise ValueError(f'Unexpected binary member {m.filename}')
                jobs.append((str(projects[rel[1]]/rel[2]),m.file_size,m.CRC))
            with ThreadPoolExecutor(max_workers=2) as pool: results=list(pool.map(file_crc,jobs))
            report['matches']=sum(x['status']=='match' for x in results)
            report['failures']=[x for x in results if x['status']!='match']
            report['extra_local_files']=sorted(set(str(x) for x in a.original_root.glob('*/*/*') if x.is_file())-set(x[0] for x in jobs))
        if a.extract_to:
            root=a.extract_to.resolve();root.mkdir(parents=True,exist_ok=True)
            marker=root/'.author_archive_complete.json'
            if marker.exists():
                old=json.loads(marker.read_text())
                if old['sha256']!=report['sha256']: raise ValueError('Different archive in destination')
                for m in files:
                    if not (root/m.filename).exists() or (root/m.filename).stat().st_size!=m.file_size: raise ValueError('Damaged extraction')
                report['cached']=True
            else:
                for i,m in enumerate(files):
                    target=root/m.filename
                    if not target.resolve().is_relative_to(root): raise ValueError('Destination traversal')
                    target.parent.mkdir(parents=True,exist_ok=True)
                    tmp=target.with_name(target.name+'.partial')
                    with z.open(m) as src,tmp.open('wb') as dst: shutil.copyfileobj(src,dst,1024*1024)
                    os.replace(tmp,target)
                    if i%1000==0: print(f'Extracted {i+1}/{len(files)}',flush=True)
                marker.write_text(json.dumps(report,indent=2)+'\n')
    report['elapsed_seconds']=time.monotonic()-start
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    if report.get('failures') or report.get('extra_local_files'): raise SystemExit(1)


if __name__=='__main__': main()
