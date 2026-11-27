import json
from pathlib import Path

from rell.coverage import KINDS, SPLITS, audit_coverage


def test_exact_identity_missing_union_and_source_paths(tmp_path):
    dataset, archive, sources = tmp_path / 'dataset', tmp_path / 'archive', []
    for split, physical in SPLITS.items():
        logical = f'IDBs/Dataset-1/{split}/x64-gcc-5-O0_lib.i64'
        source = tmp_path / physical / split / 'x64-gcc-5-O0_lib'
        source.parent.mkdir(parents=True)
        source.touch()
        sources.append({'idb_path': logical, 'path': str(source)})
        selection = dataset / 'features' / split / f'selected_{split}_Dataset-1.json'
        selection.parent.mkdir(parents=True)
        selection.write_text(json.dumps({logical: [16, 32, 48]}))
        for kind, (prefix, required) in KINDS.items():
            feature = archive / 'features' / split / f'{prefix}_Dataset-1_{split}' / 'fixture.json'
            feature.parent.mkdir(parents=True)
            feature.write_text(json.dumps({logical: {'0x10': dict.fromkeys(required, []), '0x20': {}},
                                           logical + '.wrong': {'0x30': dict.fromkeys(required, [])}}))
    manifest = tmp_path / 'sources.json'
    manifest.write_text(json.dumps(sources))
    output = tmp_path / 'output'
    report = audit_coverage(dataset, archive, manifest, output)
    assert report['status'] == 'missing_features'
    for split in SPLITS:
        for kind in KINDS:
            result = report['splits'][split]['features'][kind]
            assert (result['available'], result['missing']) == (1, 2)
            assert len(result['invalid_selected_records']) == 1
    jobs = json.loads((output / 'missing_original_all.json').read_text())
    assert [j['split'] for j in jobs] == list(SPLITS)
    assert all(j['fvas'] == [32, 48] for j in jobs)
    assert jobs[0]['extractors'] == ['disasm', 'numerical']
    assert jobs[2]['extractors'] == ['disasm', 'numerical', 'fss']
