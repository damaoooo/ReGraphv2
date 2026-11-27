import hashlib
import json
from pathlib import Path

import pytest

from rell.merge_features import KINDS, SCHEMA, merge, sha


def fixture(tmp_path):
    protocol, archive, fills, output = [tmp_path / x for x in ['protocol', 'archive', 'fills', 'output']]
    idb = 'IDBs/Dataset-1/openssl/x64-gcc-5-O0_lib.i64'
    source = tmp_path / 'original'
    source.write_bytes(b'original binary')
    sources = tmp_path / 'sources.json'
    sources.write_text(json.dumps([{'path': str(source), 'idb_path': idb}]))
    selection = protocol / 'features/training/selected_training_Dataset-1.json'
    selection.parent.mkdir(parents=True)
    selection.write_text(json.dumps({idb: [16, 32]}))
    archive.mkdir()
    (archive / '.author_archive_complete.json').write_text('{}')
    job = fills / hashlib.sha256(idb.encode()).hexdigest()[:20]
    job.mkdir(parents=True)
    settings = {'idb_path': idb, 'source': str(source), 'source_sha256': sha(source),
                'stage': 'all', 'fvas': [16, 32], 'extractors': ['disasm', 'numerical']}
    complete = {'status': 'complete', 'settings': settings, 'outputs': {}}
    for kind in settings['extractors']:
        folder, suffix = KINDS[kind]
        name = Path(idb).name.removesuffix('.i64') + suffix
        old = archive / 'features/training' / (folder + '_Dataset-1_training') / name
        old.parent.mkdir(parents=True)
        value = dict.fromkeys(SCHEMA[kind], [])
        old.write_text(json.dumps({idb: {'arch': 'x86-64', '0x10': {**value, 'origin': 'archive'}}}))
        new = job / name
        new.write_text(json.dumps({idb: {'arch': 'x86-64', '0x10': {**value, 'origin': 'fill'},
                                        '0x20': {**value, 'origin': 'fill'}}}))
        complete['outputs'][str(new)] = sha(new)
    marker = job / 'complete.json'
    def publish_marker():
        complete['fingerprint'] = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        marker.write_text(json.dumps(complete))
    publish_marker()
    args = (protocol, archive, fills, output, 'training', ['disasm', 'numerical'], sources)
    return args, idb, source, marker, complete, publish_marker


def test_exact_union_archive_precedence_and_cached_source_hash(tmp_path, monkeypatch):
    args, idb, source, marker, complete, publish = fixture(tmp_path)
    import rell.merge_features as module
    calls=[]
    real=module.sha
    def counted(path):
        calls.append(str(path))
        return real(path)
    monkeypatch.setattr(module, 'sha', counted)
    report=merge(*args)
    assert calls.count(str(source)) == 1
    for kind in ['disasm', 'numerical']:
        assert report['counts'][kind] == {'required': 2, 'archive': 1, 'new': 1}
        folder,suffix=KINDS[kind]
        payload=json.loads((args[3]/(folder+'_Dataset-1_training')/(Path(idb).name.removesuffix('.i64')+suffix)).read_text())[idb]
        assert set(payload)=={'arch','0x10','0x20'}
        assert payload['0x10']['origin']=='archive'
        assert payload['0x20']['origin']=='fill'
    assert merge(*args)==json.loads((args[3]/'complete.json').read_text())
    source.write_bytes(b'changed after publication')
    with pytest.raises(ValueError,match='source changed'):
        merge(*args)


@pytest.mark.parametrize('failure', ['source_changed', 'wrong_source', 'stale_fingerprint', 'wrong_fvas', 'corrupt_output'])
def test_invalid_fill_rejected_before_complete_publication(tmp_path, failure):
    args, idb, source, marker, complete, publish=fixture(tmp_path)
    if failure=='source_changed': source.write_bytes(b'changed')
    elif failure=='wrong_source':
        other=tmp_path/'other';other.write_bytes(source.read_bytes())
        complete['settings']['source']=str(other);publish()
    elif failure=='stale_fingerprint':
        complete['fingerprint']='wrong';marker.write_text(json.dumps(complete))
    elif failure=='wrong_fvas':complete['settings']['fvas']=[16];publish()
    else:Path(next(iter(complete['outputs']))).write_text('{}')
    with pytest.raises(ValueError): merge(*args)
    assert not args[3].exists()


def test_missing_or_invalid_payload_never_drops_selected_function(tmp_path):
    args,idb,source,marker,complete,publish=fixture(tmp_path)
    for name in complete['outputs']:
        p=Path(name);payload=json.loads(p.read_text());payload[idb]['0x20']={}
        p.write_text(json.dumps(payload));complete['outputs'][name]=sha(p)
    publish()
    with pytest.raises(ValueError,match='Missing 2'):merge(*args)
    report=json.loads(args[3].with_name('output.partial').joinpath('coverage.json').read_text())
    assert len(report['missing'])==2
    assert all(r['fva']=='0x20' for r in report['missing'])
    assert not args[3].exists()
