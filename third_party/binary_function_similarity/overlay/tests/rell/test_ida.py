"""Discrete upstream references; no framework/import-only acceptance."""
import csv
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rell.ida import digest, valid_complete, main


def module(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalize(value, key=None):
    if isinstance(value, dict):
        return {k: normalize(v, k) for k, v in value.items() if k != 'elapsed_time'}
    if isinstance(value, list):
        result = [normalize(v) for v in value]
        # CFG sets are serialized as lists by upstream; instruction order is retained.
        return sorted(result) if key in ('nodes', 'edges') else result
    return value


def payload(path):
    d = json.loads(Path(path).read_text())
    assert len(d) == 1
    return normalize(next(iter(d.values())))


def test_catalog_c_matches_reference_python():
    subprocess.run(['make', '-C', str(ROOT / 'Models/Catalog1/catalog1')], check=True, capture_output=True)
    fast = module('Models/Catalog1/catalog1/catalog_fast.py')
    slow = module('Models/Catalog1/catalog1/catalog_slow.py')
    rng = random.Random(11)
    for data in [b'\x00' * 4, b'abcd', bytes(range(256)), rng.randbytes(73), b'\xff\x00\xff\x00\x01']:
        for size in [16, 32, 64, 128]:
            assert fast.sign(data, size) == slow.slow_sign(data, size)
    with pytest.raises(Exception):
        fast.sign(b'abc', 16)


def test_cache_rejects_partial_or_changed_output(tmp_path):
    output = tmp_path / 'output.json'
    output.write_text('{}')
    marker = tmp_path / 'complete.json'
    marker.write_text(json.dumps({'fingerprint':'abc', 'outputs':{str(output):digest(output)}}))
    assert valid_complete(marker, 'abc')
    assert valid_complete(marker, 'other') is None
    output.write_text('{"incomplete":true}')
    assert valid_complete(marker, 'abc') is None
    output.unlink()
    assert valid_complete(marker, 'abc') is None


def test_license_budget_guard(tmp_path):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text('[]')
    with pytest.raises(SystemExit) as exc:
        main(['--manifest',str(manifest),'--output',str(tmp_path/'out'),
              '--ida-dir','/unused','--workers','2'])
    assert exc.value.code == 2


def test_hello_upstream_fixture():
    result = ROOT / 'artifacts/ida_hello/summary.json'
    if not result.exists():
        pytest.skip('Run documented hello IDA integration fixture first')
    job = json.loads(result.read_text())['jobs'][0]
    assert job['status'] == 'complete'
    out = Path(job['attempt']) / 'outputs'
    expected = ROOT / 'IDA_scripts/IDA_flowchart/testdata/hello_flowchart.csv'
    assert list(csv.DictReader((out / 'flowchart.csv').open())) == list(csv.DictReader(expected.open()))
    for name, reference in [
        ('hello_acfg_disasm.json','IDA_scripts/IDA_acfg_disasm/testdata/hello_acfg_disasm.json'),
        ('hello_acfg_features.json','IDA_scripts/IDA_acfg_features/testdata/hello_acfg_features.json'),
        ('hello_Capstone_True_fss.json','Models/functionsimsearch/IDA_fss/testdata/hello_Capstone_True_fss.json')]:
        assert payload(out / name) == payload(ROOT / reference)
    for size in [16,32,64,128]:
        actual = list(csv.DictReader((out / f'catalog1_{size}.csv').open()))
        expected = list(csv.DictReader((ROOT / f'Models/Catalog1/testdata/gt/test_catalog1_{size}.csv').open()))
        assert [{k:v for k,v in row.items() if k not in ('path','time')} for row in actual] == [
            {k:v for k,v in row.items() if k not in ('path','time')} for row in expected]


def test_six_architecture_upstream_disasm_fss_catalog():
    summary = ROOT / 'artifacts/ida_large_capstone304/summary.json'
    if not summary.exists():
        pytest.skip('Run documented six-architecture IDA integration fixture first')
    data = json.loads(summary.read_text())
    assert data['success'] == 6
    comparisons = 0
    for job in data['jobs']:
        out = Path(job['attempt']) / 'outputs'
        name = Path(job['settings']['idb_path']).name[:-4]
        for refdir, suffix in [
            ('IDA_scripts/IDA_acfg_disasm/testdata_large/gt', '_acfg_disasm.json'),
            ('Models/functionsimsearch/IDA_fss/testdata_large/gt', '_Capstone_True_fss.json'),
            ('IDA_scripts/IDA_acfg_features/testdata_large/gt', '_acfg_features.json')]:
            ref = ROOT / refdir / (name + suffix)
            if not ref.exists():
                continue
            actual = payload(out / ref.name)
            expected = payload(ref)
            assert {key: actual[key] for key in expected} == expected, ref
            comparisons += len(expected) - int('arch' in expected)
        for size in [16, 32, 64, 128]:
            ref = ROOT / f'Models/Catalog1/testdata_large/gt/test_catalog1_{size}.csv'
            expected = {r['address']: r for r in csv.DictReader(ref.open())
                        if Path(r['path']).name == name + '.i64'}
            actual = {r['address']: r for r in csv.DictReader((out / f'catalog1_{size}.csv').open())}
            for ea, row in expected.items():
                for key in ('address', 'size', 'catalog_hash_list'):
                    assert actual[ea][key] == row[key], (name, ea, size, key)
            comparisons += len(expected)
    assert comparisons > 2000


def test_scheduler_isolation_failure_timeout_and_workers(monkeypatch, tmp_path):
    """Fake subprocesses test scheduling only; these are not an IDA concurrency claim."""
    import threading
    import time
    import types
    import rell.ida as driver
    ida = tmp_path / 'ida'
    ida.mkdir()
    (ida / 'libidalib.so').write_bytes(b'fake-version')
    inputs = []
    for directory in ['a', 'b']:
        p = tmp_path / directory / 'same.bin'
        p.parent.mkdir()
        p.write_bytes(directory.encode())
        inputs.append({'path':str(p), 'idb_path':f'IDBs/{directory}/same.i64'})
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(inputs))
    active = 0
    peak = 0
    lock = threading.Lock()
    def fake_run(command, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(.02)
        config = json.loads(Path(command[-1]).read_text())
        out = Path(config['output'])
        out.mkdir()
        with (out/'flowchart.csv').open('w') as f:
            f.write('idb_path,fva\n' + config['idb_path'] + ',0x1\n')
        Path(config['result']).write_text(json.dumps({'status':'complete'}))
        with lock:
            active -= 1
        return types.SimpleNamespace(returncode=0)
    monkeypatch.setattr(driver.subprocess, 'run', fake_run)
    common = ['--manifest',str(manifest),'--ida-dir',str(ida)]
    assert driver.main(common+['--output',str(tmp_path/'single')]) == 0
    assert peak == 1
    peak = 0
    assert driver.main(common+['--output',str(tmp_path/'multi'),'--workers','2','--license-slots','2']) == 0
    assert peak == 2
    assert (tmp_path/'single/flowchart.csv').read_bytes() == (tmp_path/'multi/flowchart.csv').read_bytes()
    jobs = json.loads((tmp_path/'multi/summary.json').read_text())['jobs']
    assert jobs[0]['attempt'] != jobs[1]['attempt']
    # Resume uses complete hashes without starting any worker.
    def unexpected(*args, **kwargs):
        raise AssertionError('Worker unexpectedly restarted')
    monkeypatch.setattr(driver.subprocess,'run',unexpected)
    assert driver.main(common+['--output',str(tmp_path/'single')]) == 0
    assert all(x['cached'] for x in json.loads((tmp_path/'single/summary.json').read_text())['jobs'])
    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command,.001)
    monkeypatch.setattr(driver.subprocess,'run',timeout)
    assert driver.main(common+['--output',str(tmp_path/'timeout')]) == 1
    assert not (tmp_path/'timeout/flowchart.csv').exists()
    assert len(list((tmp_path/'timeout').glob('*/attempt-*/failure.json'))) == 2
