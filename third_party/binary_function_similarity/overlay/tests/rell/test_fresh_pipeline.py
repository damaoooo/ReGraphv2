import hashlib
import json
from pathlib import Path

import pytest

from rell.fresh_pipeline import aggregate, fingerprint, flowchart_proof, manifest_rows, verify_job, write
from rell.ida import digest
from rell.merge_features import KINDS, SCHEMA


def fixture(tmp_path, stage='all'):
    source = tmp_path / 'binary'
    source.write_bytes(b'\x7fELFfresh-fixture')
    row = {'idb_path': 'IDBs/Dataset-1/test.i64', 'path': str(source)}
    if stage == 'all':
        row['fvas'] = [16, 32]
    manifest = tmp_path / 'manifest.json'
    write(manifest, [row])
    extracted = tmp_path / 'extracted'
    jobdir = extracted / hashlib.sha256(row['idb_path'].encode()).hexdigest()[:20]
    jobdir.mkdir(parents=True)
    settings = {'source': str(source), 'source_sha256': digest(source), 'auto_analysis': True,
                'stage': stage, 'fvas': row.get('fvas'), 'idb_path': row['idb_path'], 'extractors': list(KINDS)}
    outputs = {}
    if stage == 'all':
        for kind, (_, suffix) in KINDS.items():
            path = jobdir / ('test' + suffix)
            write(path, {row['idb_path']: {hex(a): {field: [] for field in SCHEMA[kind]} for a in row['fvas']}})
            outputs[str(path)] = digest(path)
    else:
        path = jobdir / 'flowchart.csv'
        path.write_bytes(b'idb_path,fva\r\nIDBs/Dataset-1/test.i64,0x10\r\n')
        outputs[str(path)] = digest(path)
        (extracted / 'flowchart.csv').write_bytes(path.read_bytes())
        write(extracted / 'summary.json', {'success': 1, 'total': 1})
    write(jobdir / 'complete.json', {'status': 'complete', 'settings': settings,
                                   'measurements': {'ida_version': [9, 4, 260714]},
                                   'fingerprint': fingerprint(settings), 'outputs': outputs})
    protocol = tmp_path / 'protocol'
    write(protocol / 'features/testing/selected_testing_Dataset-1.json', {row['idb_path']: [16, 32]})
    return row, manifest, extracted, protocol, jobdir


def test_all_features_fresh_and_idempotent(tmp_path):
    _, manifest, extracted, protocol, _ = fixture(tmp_path)
    out = tmp_path / 'published'
    result = aggregate(protocol, manifest, extracted, out, 'original', 'testing')
    assert result['functions'] == 2
    assert result['identity']['archive_records'] == 0
    assert aggregate(protocol, manifest, extracted, out, 'original', 'testing') == result
    next(out.rglob('*disasm.json')).write_text('{}')
    with pytest.raises(ValueError, match='changed'):
        aggregate(protocol, manifest, extracted, out, 'original', 'testing')


def test_source_change_rejected(tmp_path):
    row, _, extracted, _, _ = fixture(tmp_path)
    Path(row['path']).write_bytes(b'\x7fELFchanged')
    with pytest.raises(ValueError, match='binary changed'):
        verify_job(extracted, row, 'original', 'all')


def test_reference_idb_mode_rejected(tmp_path):
    row, _, extracted, _, jobdir = fixture(tmp_path)
    marker = jobdir / 'complete.json'
    job = json.loads(marker.read_text())
    job['settings']['auto_analysis'] = False
    job['fingerprint'] = fingerprint(job['settings'])
    marker.write_text(json.dumps(job))
    with pytest.raises(ValueError, match='mismatch'):
        verify_job(extracted, row, 'original', 'all')


def test_missing_features_never_published(tmp_path):
    _, manifest, extracted, protocol, jobdir = fixture(tmp_path)
    marker = jobdir / 'complete.json'
    job = json.loads(marker.read_text())
    path = next(jobdir.glob('*disasm.json'))
    raw = json.loads(path.read_text())
    next(iter(raw.values())).pop('0x20')
    path.write_text(json.dumps(raw))
    job['outputs'][str(path)] = digest(path)
    marker.write_text(json.dumps(job))
    out = tmp_path / 'published'
    with pytest.raises(ValueError, match='Missing required'):
        aggregate(protocol, manifest, extracted, out, 'original', 'testing')
    assert not out.exists()


def test_flowchart_requires_verified_aggregate(tmp_path):
    _, manifest, extracted, _, _ = fixture(tmp_path, 'flowchart')
    assert flowchart_proof(extracted, manifest, 'original')['variant'] == 'original'
    (extracted / 'flowchart.csv').write_text('old author data')
    with pytest.raises(ValueError, match='differs'):
        flowchart_proof(extracted, manifest, 'original')


def test_re_requires_exact_identity_provenance(tmp_path):
    row, _, extracted, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='mapping'):
        verify_job(extracted, row, 'Oc', 'all')


def test_idb_source_rejected(tmp_path):
    row, manifest, _, _, _ = fixture(tmp_path)
    Path(row['path']).write_bytes(b'IDA database')
    with pytest.raises(ValueError, match='ELF'):
        manifest_rows(manifest)


def test_selected_manifest_cannot_drop_functions(tmp_path):
    _, manifest, extracted, protocol, _ = fixture(tmp_path)
    rows = json.loads(manifest.read_text())
    rows[0]['fvas'] = [16]
    manifest.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match='exactly cover'):
        aggregate(protocol, manifest, extracted, tmp_path / 'published', 'original', 'testing')


def test_metrics_reuse_requires_proof_and_unchanged_outputs(tmp_path):
    from rell.fresh_pipeline import finish_metrics, metrics_complete
    destination = tmp_path / 'metrics'
    destination.mkdir()
    (destination / 'metrics.csv').write_text('score\n1\n')
    gate = {'formal_ready': True, 'fresh_data_proof': 'fixture'}
    finish_metrics(destination, gate)
    assert metrics_complete(destination, gate)
    (destination / 'metrics.csv').write_text('score\n2\n')
    with pytest.raises(ValueError, match='provenance'):
        metrics_complete(destination, gate)


def test_real_neural_preprocessor_consumes_fresh_aggregate(tmp_path, monkeypatch):
    """Exercise actual preprocessing entrypoint/schema on tiny 200-opcode graphs."""
    from rell import prepare_neural
    from rell.fresh_pipeline import SPLITS
    import sys
    features = tmp_path / 'features'
    for split in SPLITS:
        work = tmp_path / split
        work.mkdir()
        row, manifest, extracted, protocol, jobdir = fixture(work)
        path = next(jobdir.glob('*disasm.json'))
        function = {'nodes': [16, 17], 'edges': [[16, 17]],
                    'basic_blocks': {'16': {'bb_mnems': ['op' + str(i) for i in range(200)]},
                                     '17': {'bb_mnems': ['op0']}}}
        path.write_text(json.dumps({row['idb_path']: {'arch': 'x86', '0x10': function, '0x20': function}}))
        marker = jobdir / 'complete.json'
        job = json.loads(marker.read_text())
        job['outputs'][str(path)] = digest(path)
        marker.write_text(json.dumps(job))
        write(protocol / 'features' / split / f'selected_{split}_Dataset-1.json', {row['idb_path']: [16, 32]})
        aggregate(protocol, manifest, extracted, features / split, 'original', split)
    output = tmp_path / 'preprocessing'
    monkeypatch.setattr(sys, 'argv', ['prepare_neural', '--features', str(features), '--output', str(output), '--splits', *SPLITS])
    prepare_neural.main()
    for split in SPLITS:
        marker = json.loads((output / ('Dataset-1_' + split) / 'opcode_complete.json').read_text())
        assert marker['functions'] == 2
        assert 'digraph_opcode_features_200.json' in marker['outputs']


def test_queue_isolates_variant_and_model_failures(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rell import fresh_pipeline as pipeline
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    logs = tmp_path / 'artifacts/logs'
    logs.mkdir(parents=True)
    for variant in pipeline.VARIANTS:
        (logs / f'fresh_{variant}_flowchart.exit').write_text('1' if variant == 'Oc' else '0')
    commands = []
    def fake_run(command, log):
        commands.append(command)
        if '--method' in command and command[command.index('--method') + 1] == 'catalog1':
            raise RuntimeError('injected independent model failure')
    monkeypatch.setattr(pipeline, 'run', fake_run)
    def fake_session(command, log, session):
        try:
            fake_run(command, log)
        except Exception:
            log.with_suffix('.exit').write_text('1\n')
            raise
        log.with_suffix('.exit').write_text('0\n')
    monkeypatch.setattr(pipeline, 'run_model_session', fake_session)
    collected = []
    monkeypatch.setattr(pipeline, 'collect_results', lambda: collected.append(True))
    args = SimpleNamespace(workers=24, license_slots=24, ida_dir=tmp_path, seed=11,
                           memory_gib=5, model_cpus=4, model_memory='48g')
    with pytest.raises(RuntimeError, match='queue has failures'):
        pipeline.queue(args)
    status = json.loads((tmp_path / 'runs/fresh/queue_status.json').read_text())
    assert status['Oc']['error']
    for variant in ('original', 'O3'):
        assert status[variant]['methods']['fss'] == 'complete'
        assert status[variant]['methods']['asm2vec'] == 'complete'
        assert status[variant]['methods']['catalog1']['error']
        assert all(x == 'complete' for x in status[variant]['stages'].values())
    assert len(commands) == 18
    assert all('--method' not in c for c in commands[:8])
    assert all('--method' in c for c in commands[8:])
    assert len(collected) == 10
    assert (tmp_path / 'runs/fresh/original/logs/queue_catalog1.exit').read_text() == '1\n'


def test_features_cannot_use_changed_binary_after_selection(tmp_path):
    row, _, extracted, _, _ = fixture(tmp_path)
    row['expected_source_sha256'] = 'earlier-flowchart-source-hash'
    with pytest.raises(ValueError, match='between fresh flowchart'):
        verify_job(extracted, row, 'original', 'all')


def test_non_94_extraction_measurement_rejected(tmp_path):
    row, _, extracted, _, jobdir = fixture(tmp_path)
    marker = jobdir / 'complete.json'
    job = json.loads(marker.read_text())
    job['measurements']['ida_version'] = [9, 3, 123]
    marker.write_text(json.dumps(job))
    with pytest.raises(ValueError, match='IDA 9.4'):
        verify_job(extracted, row, 'original', 'all')


def test_memory_resource_units():
    from rell.fresh_pipeline import memory_bytes
    assert memory_bytes('48g') == 48 * 1024**3
    assert memory_bytes('512M') == 512 * 1024**2
    with pytest.raises(ValueError):
        memory_bytes('unlimited')


@pytest.mark.parametrize('exitcode', [0, 3])
def test_method_session_script_records_real_exit(tmp_path, monkeypatch, exitcode):
    import shlex
    import subprocess
    import sys
    from rell import fresh_pipeline as pipeline
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    real_run = subprocess.run
    def simulated_tmux(command, **kwargs):
        if command[:2] == ['tmux', 'has-session']:
            return subprocess.CompletedProcess(command, 1)
        assert command[:2] == ['tmux', 'new-session']
        # Execute the actual generated shell script, with tmux lifecycle simulated.
        real_run(shlex.split(command[-1]), cwd=tmp_path, check=False)
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(pipeline.subprocess, 'run', simulated_tmux)
    log = tmp_path / 'logs/result.log'
    command = [sys.executable, '-c', 'print("actual execution"); raise SystemExit(%d)' % exitcode]
    if exitcode:
        with pytest.raises(RuntimeError, match='failed or interrupted'):
            pipeline.run_model_session(command, log, 'fixture')
    else:
        pipeline.run_model_session(command, log, 'fixture')
    assert log.with_suffix('.exit').read_text().strip() == str(exitcode)
    assert log.read_text().strip() == 'actual execution'


def test_parallel_aggregate_and_partial_resume_exact(tmp_path):
    import shutil
    from rell.fresh_pipeline import tree_hashes
    _, manifest, extracted, protocol, _ = fixture(tmp_path)
    serial = tmp_path / 'serial'
    parallel = tmp_path / 'parallel'
    aggregate(protocol, manifest, extracted, serial, 'original', 'testing', workers=1)
    # Preserve a previously published per-file output in an interrupted staging dir.
    source = next(serial.rglob('*disasm.json'))
    target = parallel.with_name('parallel.partial') / source.relative_to(serial)
    target.parent.mkdir(parents=True)
    shutil.copyfile(source, target)
    original_mtime = target.stat().st_mtime_ns
    aggregate(protocol, manifest, extracted, parallel, 'original', 'testing', workers=2)
    assert tree_hashes(serial) == tree_hashes(parallel)
    assert (parallel/source.relative_to(serial)).stat().st_mtime_ns == original_mtime
