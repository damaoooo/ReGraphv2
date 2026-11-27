"""Exact original-function coverage and IDA extraction manifests.

Reads feature files one at a time. Archive provenance is recorded separately;
key coverage is not a claim of cross-version numerical feature equivalence.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .protocol import file_sha256

KINDS = {'disassembly': ('acfg_disasm', {'nodes', 'edges', 'basic_blocks'}),
         'numeric': ('acfg_features', {'nodes', 'edges', 'basic_blocks', 'features'}),
         'fss': ('fss', {'nodes', 'edges', 'instructions'})}
SPLITS = {'training': 'train', 'validation': 'validation', 'testing': 'test'}


def audit_coverage(dataset, archive, source_manifest, output):
    dataset, archive, output = map(Path, (dataset, archive, output))
    source_manifest = Path(source_manifest)
    sources = json.loads(source_manifest.read_text())
    mapping = {r['idb_path']: r['path'] for r in sources}
    if len(mapping) != len(sources):
        raise ValueError('Duplicate logical source binary')
    report = {'dataset': str(dataset), 'archive': str(archive),
              'source_manifest_sha256': file_sha256(source_manifest),
              'identity': 'exact logical idb_path and integer function virtual address',
              'scope': 'feature key/schema coverage; not numerical equivalence', 'splits': {}}
    output.mkdir(parents=True, exist_ok=True)
    union_jobs = []
    for split, physical_split in SPLITS.items():
        selection_path = dataset / 'features' / split / f'selected_{split}_Dataset-1.json'
        selected = {p: set(a) for p, a in json.loads(selection_path.read_text()).items()}
        stats = {'selected_sha256': file_sha256(selection_path), 'functions': sum(map(len, selected.values())),
                 'binaries': len(selected), 'source_missing': [], 'features': {}}
        missing_by_kind = {}
        for kind, (prefix, required) in KINDS.items():
            found = {p: set() for p in selected}
            inventory, invalid = [], []
            for path in sorted((archive / 'features' / split / f'{prefix}_Dataset-1_{split}').glob('*.json')):
                # Read each original payload once; no fuzzy filename matching.
                payload = json.loads(path.read_bytes())
                inventory.append({'path': str(path), 'bytes': path.stat().st_size})
                for logical, functions in payload.items():
                    if logical not in selected:
                        continue
                    for address, value in functions.items():
                        try:
                            address_int = int(address, 16)
                        except ValueError:
                            continue  # archive-level metadata, e.g. architecture
                        if address_int not in selected[logical]:
                            continue
                        if not isinstance(value, dict) or not required <= value.keys():
                            invalid.append([logical, address])
                        else:
                            found[logical].add(address_int)
            missing = {p: sorted(a - found[p]) for p, a in selected.items() if a - found[p]}
            missing_by_kind[kind] = missing
            jobs = []
            for logical, addresses in missing.items():
                if logical not in mapping:
                    raise ValueError('Missing authoritative source mapping: ' + logical)
                jobs.append({'path': mapping[logical], 'idb_path': logical, 'split': split, 'fvas': addresses,
                             'extractors': [{'disassembly': 'disasm', 'numeric': 'numerical', 'fss': 'fss'}[kind]]})
            target = output / f'missing_original_{kind}_{split}.json'
            target.write_text(json.dumps(jobs))
            stats['features'][kind] = {'available': sum(map(len, found.values())),
                'missing': sum(map(len, missing.values())), 'missing_binaries': len(missing),
                'invalid_selected_records': invalid, 'manifest': str(target),
                'manifest_sha256': file_sha256(target), 'archive_files': inventory}
            print(split, kind, stats['features'][kind]['available'], stats['features'][kind]['missing'], flush=True)
        for logical in sorted(selected):
            source = Path(mapping[logical])
            expected_suffix = Path(physical_split) / Path(logical).parent.name / Path(logical).name.removesuffix('.i64')
            if not str(source).endswith(str(expected_suffix)):
                raise ValueError('Source split/path mismatch: ' + str(source))
            if not source.is_file():
                stats['source_missing'].append(str(source))
            missing = {k: v.get(logical, []) for k, v in missing_by_kind.items() if k != 'fss' or split == 'testing'}
            union = sorted(set().union(*map(set, missing.values())))
            if union:
                union_jobs.append({'path': str(source), 'idb_path': logical, 'split': split,
                                   'fvas': union, 'missing_features': missing,
                                   'extractors': [{'disassembly': 'disasm', 'numeric': 'numerical', 'fss': 'fss'}[k] for k, v in missing.items() if v]})
        split_target = output / f'missing_original_all_{split}.json'
        split_target.write_text(json.dumps([j for j in union_jobs if j['split'] == split]))
        stats['union_manifest'] = str(split_target)
        stats['union_manifest_sha256'] = file_sha256(split_target)
        report['splits'][split] = stats
    target = output / 'missing_original_all.json'
    target.write_text(json.dumps(union_jobs))
    report['union_manifest'] = str(target)
    report['union_manifest_sha256'] = file_sha256(target)
    report['status'] = 'complete' if all(not s['source_missing'] and all(f['missing'] == 0 for f in s['features'].values()) for s in report['splits'].values()) else 'missing_features'
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--archive', required=True)
    p.add_argument('--source-manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--report', required=True)
    a = p.parse_args()
    result = audit_coverage(a.dataset, a.archive, a.source_manifest, a.output)
    Path(a.report).write_text(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
