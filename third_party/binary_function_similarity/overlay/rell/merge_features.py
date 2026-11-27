"""REFERENCE ONLY: archive + IDA fill experiments superseded by approved v1.2.

No functions are removed. Missing or corrupt required features stop publication.
Usable archived records take precedence over overlapping IDA fills; these may
differ across IDA versions. Fill identity and source bytes are verified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

KINDS={'disasm':('acfg_disasm','_acfg_disasm.json'),
       'numerical':('acfg_features','_acfg_features.json'),
       'fss':('fss','_Capstone_True_fss.json')}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


SCHEMA = {'disasm': {'nodes', 'edges', 'basic_blocks'},
          'numerical': {'nodes', 'edges', 'basic_blocks', 'features'},
          'fss': {'nodes', 'edges', 'instructions'}}


def usable(value, kind):
    return isinstance(value, dict) and SCHEMA[kind] <= value.keys()


def merge(protocol, archive, fills, output, split, kinds,
          source_manifest=Path('artifacts/ida_original_manifest.json')):
    formal_root = Path(__file__).resolve().parents[1] / 'runs/fresh'
    if output.resolve().is_relative_to(formal_root):
        raise ValueError('Author archive merging is prohibited for fresh formal experiments by v1.2')
    selection_path=protocol/'features'/split/f'selected_{split}_Dataset-1.json'
    selection=json.loads(selection_path.read_text())
    source_rows=json.loads(source_manifest.read_text())
    sources={r['idb_path']: str(Path(r['path']).resolve()) for r in source_rows}
    if len(sources)!=len(source_rows) or set(selection)-set(sources):
        raise ValueError('Missing or duplicate authoritative source identity')
    identity={'selection_sha256':sha(selection_path),'split':split,'kinds':kinds,
              'archive_marker_sha256':sha(archive/'.author_archive_complete.json'),
              'source_manifest_sha256':sha(source_manifest)}
    if output.exists():
        previous=json.loads((output/'complete.json').read_text())
        if previous['identity']!=identity:raise ValueError('Completed feature set identity mismatch')
        for source,digest in previous['source_hashes'].items():
            if sha(source)!=digest:raise ValueError('Completed feature source changed')
        for filename,digest in previous['output_hashes'].items():
            if sha(output/filename)!=digest:raise ValueError('Completed feature corruption')
        return previous
    staging=output.with_name(output.name+'.partial');staging.mkdir(parents=True,exist_ok=True)
    report={'identity':identity,'counts':{},'missing':[],'output_hashes':{},'fill_provenance':{},'source_hashes':{}}
    started=time.monotonic()
    verified_fills={}
    for kind in kinds:
        folder,suffix=KINDS[kind]
        target=staging/f'{folder}_Dataset-1_{split}';target.mkdir(exist_ok=True)
        reused=generated=0
        for idb,addresses in sorted(selection.items()):
            needed={hex(a) for a in addresses}
            filename=Path(idb).name.removesuffix('.i64')+suffix
            existing=archive/'features'/split/f'{folder}_Dataset-1_{split}'/filename
            original={}
            if existing.exists():original=json.loads(existing.read_text())[idb]
            key=hashlib.sha256(idb.encode()).hexdigest()[:20]
            marker=fills/key/'complete.json';new={}
            if marker.exists():
                if idb not in verified_fills:
                    complete=json.loads(marker.read_text())
                    settings=complete['settings']
                    fingerprint=hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()
                    if complete.get('status')!='complete' or fingerprint!=complete['fingerprint']:
                        raise ValueError('Invalid fill completion fingerprint')
                    if settings['idb_path']!=idb or settings['source']!=sources[idb]:
                        raise ValueError('Fill identity/source mismatch')
                    if settings['stage']!='all' or sha(settings['source'])!=settings['source_sha256']:
                        raise ValueError('Fill source hash/stage mismatch')
                    report['source_hashes'][settings['source']]=settings['source_sha256']
                    verified_fills[idb]=complete
                complete=verified_fills[idb]
                matches=[Path(p) for p in complete['outputs'] if Path(p).name.endswith(suffix)]
                if matches:
                    if len(matches)!=1:raise ValueError('Ambiguous feature output')
                    src=matches[0]
                    if sha(src)!=complete['outputs'][str(src)]:raise ValueError('Fill output hash mismatch')
                    if kind not in complete['settings']['extractors']:
                        raise ValueError('Fill extractor configuration mismatch')
                    new=json.loads(src.read_text())[idb]
                    allowed=complete['settings'].get('fvas')
                    allowed_set=set(allowed) if allowed is not None else None
                    if allowed_set is not None and any(int(a,16) not in allowed_set for a in needed & new.keys()):
                        raise ValueError('Fill address outside extraction selection')
                    report['fill_provenance'][idb]=complete['fingerprint']
            merged={}
            if 'arch' in original or 'arch' in new:
                if 'arch' in original and 'arch' in new and original['arch']!=new['arch']:
                    raise ValueError('Actual architecture mismatch')
                merged['arch']=original.get('arch',new.get('arch'))
            for addr in sorted(needed,key=lambda x:int(x,16)):
                if usable(original.get(addr),kind):merged[addr]=original[addr];reused+=1
                elif usable(new.get(addr),kind):merged[addr]=new[addr];generated+=1
                else:report['missing'].append({'kind':kind,'idb_path':idb,'fva':addr})
            dst=target/filename;dst.write_text(json.dumps({idb:merged}))
            report['output_hashes'][str(dst.relative_to(staging))]=sha(dst)
        report['counts'][kind]={'required':sum(map(len,selection.values())),'archive':reused,'new':generated}
    report['wall_seconds']=time.monotonic()-started
    (staging/'coverage.json').write_text(json.dumps(report,indent=2)+'\n')
    if report['missing']:raise ValueError(f"Missing {len(report['missing'])} required features; no complete dataset published")
    (staging/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    staging.rename(output)
    return report


def main():
    p=argparse.ArgumentParser(__doc__)
    for key in ['protocol','archive','fills','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--split',choices=['training','validation','testing'],required=True)
    p.add_argument('--kinds',nargs='+',choices=list(KINDS),default=['disasm','numerical'])
    p.add_argument('--source-manifest',type=Path,default=Path('artifacts/ida_original_manifest.json'))
    a=p.parse_args();r=merge(a.protocol,a.archive,a.fills,a.output,a.split,a.kinds,a.source_manifest)
    print(json.dumps({k:v for k,v in r.items() if k not in ['output_hashes','fill_provenance','missing']},indent=2))


if __name__=='__main__':main()
