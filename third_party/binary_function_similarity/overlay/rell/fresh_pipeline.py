"""Fresh binary-only Dataset-1 pipeline; never imports an author feature archive.

Run prepare after full flowcharts finish, extract with explicit resource limits,
then aggregate and audit. Models require the passed audit bound to fresh data.
Existing outputs are verified, never silently overwritten or accepted by name.
"""
import argparse
import csv
import hashlib
import fcntl
import os
import re
import shlex
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile

from rell.ida import digest
from rell.merge_features import KINDS, usable

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ('training', 'validation', 'testing')
VARIANTS = ('original', 'Oc', 'O3')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True) + '\n'
    if path.exists():
        if read(path) != value:
            raise ValueError('Existing artifact differs: ' + str(path))
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def selection(protocol, split):
    return read(protocol / 'features' / split / f'selected_{split}_Dataset-1.json')


def manifest_rows(path):
    rows = read(path)
    indexed = {r['idb_path']: r for r in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError('Empty or duplicate source manifest')
    for row in rows:
        source = Path(row['path']).resolve(strict=True)
        with source.open('rb') as stream:
            if stream.read(4) != b'\x7fELF':
                raise ValueError('Fresh sources must be ELF binaries, not IDBs')
    return indexed


def verify_job(directory, row, variant, stage, kinds=()):
    key = hashlib.sha256(row['idb_path'].encode()).hexdigest()[:20]
    marker = directory / key / 'complete.json'
    job = read(marker)
    version = job.get('measurements', {}).get('ida_version', [])
    if not isinstance(version, list) or version[:2] != [9, 4]:
        raise ValueError('Fresh extraction requires verified IDA 9.4 measurements')
    settings = job['settings']
    if job.get('status') != 'complete' or fingerprint(settings) != job['fingerprint']:
        raise ValueError('Invalid fresh job completion')
    expected = {'idb_path': row['idb_path'], 'source': str(Path(row['path']).resolve()),
                'stage': stage, 'auto_analysis': True, 'fvas': row.get('fvas')}
    if any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError('Fresh job source/stage/selection mismatch')
    if row.get('expected_source_sha256', settings['source_sha256']) != settings['source_sha256']:
        raise ValueError('Binary changed between fresh flowchart selection and feature extraction')
    if digest(row['path']) != settings['source_sha256']:
        raise ValueError('Fresh binary changed')
    if not set(kinds) <= set(settings['extractors']):
        raise ValueError('Missing extractor')
    if variant != 'original':
        if (settings.get('variant') != variant or not settings.get('require_mapped_identities')
                or settings.get('identity_path') != str(Path(row['identity_path']).resolve())
                or settings.get('identity_sha256') != digest(row['identity_path'])
                or row.get('expected_identity_sha256', settings.get('identity_sha256')) != settings.get('identity_sha256')):
            raise ValueError('Missing or changed exact .re identity mapping')
    for output, sha in job['outputs'].items():
        p = Path(output).resolve()
        if not p.is_relative_to((directory / key).resolve()) or digest(p) != sha:
            raise ValueError('Fresh output escaped job or changed')
    return job


def flowchart_proof(directory, manifest, variant):
    rows = manifest_rows(manifest)
    if any(row.get('fvas') is not None for row in rows.values()):
        raise ValueError('Full flowchart manifest must not preselect functions')
    summary = read(directory / 'summary.json')
    if summary['success'] != len(rows) or summary['total'] != len(rows):
        raise ValueError('Full flowchart extraction incomplete')
    name = 'flowchart.csv' if variant == 'original' else 'flowchart_mapped.csv'
    jobs = {idb: verify_job(directory, row, variant, 'flowchart') for idb, row in rows.items()}
    # Bind the aggregate to the verified worker outputs, not merely its filename.
    with tempfile.TemporaryFile(mode='w+', newline='') as merged:
        writer = None
        for idb in sorted(jobs):
            matches = [Path(p) for p in jobs[idb]['outputs'] if Path(p).name == name]
            if len(matches) != 1:
                raise ValueError('Missing/ambiguous worker flowchart')
            with matches[0].open() as stream:
                reader = csv.DictReader(stream)
                if writer is None:
                    writer = csv.DictWriter(merged, fieldnames=reader.fieldnames)
                    writer.writeheader()
                elif reader.fieldnames != writer.fieldnames:
                    raise ValueError('Flowchart schema mismatch')
                writer.writerows(reader)
        merged.seek(0)
        h = hashlib.sha256()
        for chunk in iter(lambda: merged.read(1024 * 1024), ''):
            h.update(chunk.encode())
        if h.hexdigest() != digest(directory / name):
            raise ValueError('Merged flowchart differs from fresh workers')
    return {'variant': variant, 'source_manifest_sha256': digest(manifest),
            'flowchart_sha256': digest(directory / name),
            'source_hashes': {k: v['settings']['source_sha256'] for k, v in jobs.items()},
            'identity_hashes': {k: v['settings'].get('identity_sha256') for k, v in jobs.items()},
            'jobs': {k: v['fingerprint'] for k, v in jobs.items()}}


def tree_hashes(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def prepare(directory, manifest, output, variant, seed):
    proof = flowchart_proof(directory, manifest, variant)
    proof['seed'] = seed
    proof['protocol_code_sha256'] = digest(ROOT / 'rell/protocol.py')
    protocol = output / 'protocol'
    marker = output / 'fresh_protocol.json'
    if protocol.exists():
        prior = read(marker)
        if prior['input'] != proof or prior['outputs'] != tree_hashes(protocol):
            raise ValueError('Fresh protocol provenance mismatch')
    else:
        from rell.protocol import build
        build(directory / ('flowchart.csv' if variant == 'original' else 'flowchart_mapped.csv'), protocol, seed)
        write(marker, {'input': proof, 'outputs': tree_hashes(protocol)})
    rows = manifest_rows(manifest)
    for split in SPLITS:
        selected = selection(protocol, split)
        if not selected or set(selected) - rows.keys():
            raise ValueError('Selected functions lack fresh source identity')
        full = []
        for idb, addresses in sorted(selected.items()):
            if not addresses or len(addresses) != len(set(addresses)):
                raise ValueError('Empty/duplicate function selection')
            full.append({**rows[idb], 'fvas': sorted(addresses),
                         'expected_source_sha256': proof['source_hashes'][idb],
                         'expected_identity_sha256': proof['identity_hashes'][idb],
                         'extractors': ['disasm', 'numerical', 'fss']})
        write(output / 'manifests' / (split + '.json'), full)
    return proof


def aggregate_file(task):
    idb, addresses, job, staging, split = task
    base = Path(idb).name.removesuffix('.i64')
    for kind, (folder, suffix) in KINDS.items():
        matches = [Path(p) for p in job['outputs'] if p.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError('Missing or ambiguous fresh feature output')
        raw = read(matches[0])
        if set(raw) != {idb}:
            raise ValueError('Feature identity mismatch')
        values = raw[idb]
        result = {'arch': values['arch']} if 'arch' in values else {}
        for address in addresses:
            addr = hex(address)
            if not usable(values.get(addr), kind):
                raise ValueError(f'Missing required fresh feature {kind}: {idb}:{addr}')
            result[addr] = values[addr]
        write(staging / f'{folder}_Dataset-1_{split}' / (base + suffix), {idb: result})


def aggregate(protocol, manifest, extracted, output, variant, split, workers=1):
    if workers < 1:
        raise ValueError("workers must be positive")
    rows = manifest_rows(manifest)
    selected = selection(protocol, split)
    if set(rows) != set(selected) or any(sorted(r['fvas']) != sorted(selected[k]) for k, r in rows.items()):
        raise ValueError('Feature manifest does not exactly cover fresh selection')
    jobs = {k: verify_job(extracted, r, variant, 'all', KINDS) for k, r in rows.items()}
    identity = {'variant': variant, 'split': split, 'manifest_sha256': digest(manifest),
                'selection': fingerprint(selected), 'jobs': {k: j['fingerprint'] for k, j in jobs.items()},
                'archive_records': 0}
    if output.exists():
        prior = read(output / 'complete.json')
        actual = tree_hashes(output)
        actual.pop('complete.json')
        if prior['identity'] != identity or actual != prior['outputs']:
            raise ValueError('Published feature set changed')
        return prior
    staging = output.with_name(output.name + '.partial')
    staging.mkdir(parents=True, exist_ok=True)
    names = [Path(idb).name.removesuffix('.i64') for idb in selected]
    if len(set(names)) != len(names):
        raise ValueError('Output basename collision')
    tasks = ((idb, addresses, jobs[idb], staging, split)
             for idb, addresses in sorted(selected.items()))
    if workers == 1:
        for task in tasks:
            aggregate_file(task)
    else:
        # Submit only one task per process at a time; no large corpus replication.
        with ProcessPoolExecutor(max_workers=workers,
                mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = {}
            for _ in range(workers):
                task = next(tasks, None)
                if task is not None:pending[pool.submit(aggregate_file, task)] = task[0]
            while pending:
                future = next(as_completed(pending))
                future.result()
                del pending[future]
                task = next(tasks, None)
                if task is not None:pending[pool.submit(aggregate_file, task)] = task[0]
    count = sum(map(len, selected.values()))
    hashes = tree_hashes(staging)
    report = {'identity': identity, 'functions': count, 'outputs': hashes, 'output_hashes': hashes,
              'counts': {kind: {'required': count, 'new': count, 'archive': 0} for kind in KINDS}}
    write(staging / 'complete.json', report)
    staging.rename(output)
    return report


def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def memory_bytes(value):
    match = re.fullmatch(r'(\d+(?:\.\d+)?)([kKmMgG]?)', str(value))
    if not match:
        raise ValueError('Memory limit must be bytes or k/m/g units')
    return int(float(match[1]) * {'': 1, 'k': 1024, 'm': 1024**2, 'g': 1024**3}[match[2].lower()])


@contextmanager
def resource_budget(memory):
    """Reserve memory before launch; retain 32 GiB for other machine work."""
    budget = memory_bytes(memory)
    path = ROOT / 'runs/fresh/container_reservations.json'
    lock = path.with_suffix('.lock')
    pid = str(os.getpid())
    while True:
        with exclusive(lock):
            reservations = read(path) if path.exists() else {}
            for owner in list(reservations):
                try:
                    os.kill(int(owner), 0)
                except ProcessLookupError:
                    del reservations[owner]
            available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                                 if line.startswith('MemAvailable:'))) * 1024
            headroom = available >= budget + sum(reservations.values()) + 32 * 1024**3
            cpu_ready = os.getloadavg()[0] < max(1, (os.cpu_count() or 1) - 4)
            if headroom and cpu_ready:
                reservations[pid] = budget
                path.write_text(json.dumps(reservations))
                break
        print('Waiting for CPU/memory headroom before fresh container launch', flush=True)
        time.sleep(30)
    try:
        yield
    finally:
        with exclusive(lock):
            reservations = read(path)
            reservations.pop(pid, None)
            path.write_text(json.dumps(reservations))


def container(image, command, output, log, cpus, memory, extra_mounts=()):
    with resource_budget(memory):
        run(['docker', 'run', '--rm', f'--cpus={cpus}', f'--memory={memory}', '--network=none',
         '-e', 'CUDA_VISIBLE_DEVICES=-1', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
         '-e', 'OMP_NUM_THREADS=1', '-e', 'OPENBLAS_NUM_THREADS=1', '-e', 'PYTHONHASHSEED=0',
         '-e', f'TF_NUM_INTRAOP_THREADS={cpus}', '-e', 'TF_NUM_INTEROP_THREADS=1',
         '-v', f'{ROOT}:/repo:ro', '-v', f'{output}:{inside(output)}',
         *extra_mounts, image, *command], log)


def inside(path):
    return '/repo/' + str(Path(path).resolve().relative_to(ROOT))


def data_proof(output):
    protocol = read(output / 'fresh_protocol.json')
    if protocol['outputs'] != tree_hashes(output / 'protocol'):
        raise ValueError('Protocol changed')
    for split in SPLITS:
        folder = output / 'features' / split
        report = read(folder / 'complete.json')
        actual = tree_hashes(folder)
        actual.pop('complete.json')
        if report['outputs'] != actual or report['identity']['archive_records'] != 0:
            raise ValueError('Fresh features changed')
    return {'fresh_protocol_sha256': digest(output / 'fresh_protocol.json'),
            'features': {s: digest(output / 'features' / s / 'complete.json') for s in SPLITS}}


def metrics_complete(directory, gate):
    """Only reuse metrics whose complete outputs and reviewed input gate match."""
    if not directory.exists():
        return False
    marker = directory / 'fresh_metrics_complete.json'
    prior = read(marker)
    actual = tree_hashes(directory)
    actual.pop('fresh_metrics_complete.json')
    if prior != {'gate': gate, 'outputs': actual}:
        raise ValueError('Completed metrics provenance mismatch')
    return True


def finish_metrics(directory, gate):
    write(directory / 'formal_gate.json', gate)
    outputs = tree_hashes(directory)
    outputs.pop('fresh_metrics_complete.json', None)
    write(directory / 'fresh_metrics_complete.json', {'gate': gate, 'outputs': outputs})


def models(output, gate_path, cpus, memory, method):
    proof = data_proof(output)
    gate = read(gate_path)
    if (gate.get('formal_ready') is not True or gate.get('fresh_data_proof') != proof
            or gate.get('provenance_policy') != 'fresh-binaries-ida9.4-v1.2'):
        raise ValueError('Reviewed formal gate must bind this exact fresh protocol/features')
    if gate.get('fresh_protocol_audit_sha256') != digest(output / 'fresh_protocol_audit.json'):
        raise ValueError('Fresh protocol audit changed')
    for name, expected in gate.get('implementation_smoke_evidence', {}).items():
        if digest(ROOT / 'reports' / name) != expected:
            raise ValueError('Implementation smoke evidence changed')
    if gate.get('execution_provenance') != execution_provenance():
        raise ValueError('Source revision or container images changed after fresh audit')
    token = fingerprint(proof)
    if gate.get('input_fingerprint') != token:
        raise ValueError('Fresh gate input fingerprint mismatch')
    # Use the validated supplied gate; retain earlier experiment gates intact.
    if metrics_complete(output / (method + '_metrics'), gate):
        return
    def docker(image, command, name, extra=()):
        container(image, command, output, output / 'logs' / (name + '.log'), cpus, memory, extra)
    base = inside(output)
    for method in [method] if method in ('catalog1', 'fss') else []:
        dest = output / ('formal_' + method + '_features')
        dest.mkdir(exist_ok=True)
        prefix = 'acfg_disasm' if method == 'catalog1' else 'fss'
        docker('rell-' + method + ':cpu', ['env', 'PYTHONPATH=/code', 'python', '/repo/rell/fuzzy.py',
               '--method', method, '--input', base + '/features/testing/' + prefix + '_Dataset-1_testing',
               '--output', inside(dest), '--workers', str(cpus)], method)
        from rell.score import score_dataset
        metrics = output / (method + '_metrics')
        if not metrics_complete(metrics, gate):
            score_dataset(output / 'protocol', [dest / 'features.csv'], method,
                          'signature128' if method == 'catalog1' else 'G+M(0,1,1)', metrics)
        finish_metrics(metrics, gate)
    if method in ('gmn', 's2v-opc'):
        with exclusive(output / 'preprocessing.lock'):
            docker('rell-gmn:cpu', ['python', '/repo/rell/prepare_neural.py', '--features', base + '/features',
               '--output', base + '/preprocessing', '--splits', *SPLITS], 'prepare_neural')
    for model, image in [('gmn', 'rell-gmn:cpu'), ('s2v-opc', 'rell-s2v:cpu')]:
        if model != method:
            continue
        dest = output / model
        dest.mkdir(exist_ok=True)
        common = ['python', '/repo/rell/model_run.py', '--model', model, '--dataset-root', base + '/protocol',
                  '--features-root', base + '/preprocessing', '--output', '/output',
                  '--input-fingerprint', token, '--gate-report', inside(gate_path)]
        restore = ['--restore'] if list((dest / 'checkpoints').glob('*.training-state.pkl')) else []
        docker(image, common + ['--mode', 'train'] + restore, model + '_train', ['-v', f'{dest}:/output'])
        docker(image, common + ['--mode', 'test'], model + '_test', ['-v', f'{dest}:/output'])
        neural_metrics(output, model, gate)
    if method != 'asm2vec':
        return
    from rell.asm_original import verify_walk_coverage
    for split in ('training', 'testing'):
        walks = output / ('asm_walks_' + split)
        args = ['python', '/repo/Models/Asm2vec/i2v_preprocessing_serial.py', '-i',
                base + f'/features/{split}/acfg_disasm_Dataset-1_{split}', '-o', inside(walks),
                '--workers', str(max(1, cpus - 1))]
        if split == 'testing':
            args += ['-v', base + '/asm_walks_training/vocabulary.csv']
        if not (walks / 'complete.json').exists():
            docker('rell-asm2vec:cpu', args, 'asm_walks_' + split)
        verify_walk_coverage(walks, output / 'protocol/features' / split / f'selected_{split}_Dataset-1.json')
        dest = output / ('asm2vec' if split == 'training' else 'asm2vec_inference')
        marker = dest / 'fresh_complete.json'
        identity = {'proof': proof, 'walks': digest(walks / 'complete.json'), 'epochs': 10, 'workers': cpus}
        if marker.exists():
            if read(marker)['identity'] != identity or read(marker)['outputs'] != {k: v for k, v in tree_hashes(dest).items() if k != 'fresh_complete.json'}:
                raise ValueError('Asm2vec completion changed')
            continue
        if dest.exists() and any(dest.iterdir()):
            raise ValueError('Incomplete Asm2vec run preserved: unsafe resume prohibited')
        args = ['python', '/repo/Models/Asm2vec/i2v.py', '--asm2vec',
                '--train' if split == 'training' else '--inference', '-e', '10', '-w', str(cpus),
                '--inputdir', inside(walks), '-o', inside(dest)]
        if split == 'testing':
            args += ['-c', base + '/asm2vec']
        docker('rell-asm2vec:cpu', args, 'asm_' + split)
        write(marker, {'identity': identity, 'outputs': tree_hashes(dest)})
    from rell.score import score_dataset
    dest = output / 'asm2vec_metrics'
    if not metrics_complete(dest, gate):
        score_dataset(output / 'protocol', [output / 'asm2vec_inference/embeddings.csv'], 'asm2vec', 'custom Asm2vec10/10epochs', dest)
    finish_metrics(dest, gate)


def neural_metrics(output, model, gate):
    if metrics_complete(output / (model + '_metrics'), gate):
        return
    import pandas as pd
    from rell.evaluation import attach_scores, ranking_metrics, auc_metrics
    rows = []
    for rank, metric in [(False, auc_metrics), (True, ranking_metrics)]:
        scored = {}
        for sign in ('pos', 'neg'):
            source = sign + ('_rank' if rank else '') + '_testing_Dataset-1.csv'
            prediction = source.replace('.csv', '_sim.csv')
            if sign == 'pos' and not rank:
                prediction = 'pos_testing_Dataset-_sim2.csv'
            scored[sign] = attach_scores(pd.read_csv(output / 'protocol/pairs/testing' / source),
                                         pd.read_csv(output / model / prediction), alignment='row')
        result = metric(scored['pos'], scored['neg'])
        result['metric_family'] = 'ranking' if rank else 'similarity'
        rows.append(result)
    dest = output / (model + '_metrics')
    dest.mkdir(exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(dest / 'metrics.csv', index=False)
    finish_metrics(dest, gate)


def execution_provenance():
    families = ['Models/GGSNN-GMN', 'Models/GNN-s2v', 'Models/Asm2vec',
                'Models/Catalog1', 'Models/functionsimsearch', 'rell']
    hashes = {}
    for folder in families:
        for path in sorted((ROOT / folder).rglob('*.py')):
            hashes[str(path.relative_to(ROOT))] = digest(path)
    hashes['uv.lock'] = digest(ROOT / 'uv.lock')
    images = {}
    for model in ('gmn', 's2v', 'asm2vec', 'catalog1', 'fss'):
        tag = 'rell-' + model + ':cpu'
        images[tag] = subprocess.check_output(['docker', 'image', 'inspect', '--format', '{{.Id}}', tag], text=True).strip()
    return {'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'source_sha256': hashes, 'container_image_ids': images, 'cpu_only': True}


def audit_gate(output, variant):
    """Audit fresh protocol and bind existing implementation smoke evidence."""
    from rell.score import audit_dataset
    proof = data_proof(output)
    audit = audit_dataset(output / 'protocol', enforce_release_counts=False)
    if audit['status'] != 'passed' or audit['issues']:
        raise ValueError('Fresh protocol audit failed')
    neural = read(ROOT / 'reports/FRESH_REAL_INPUT_MODEL_GATES.json')
    for model in ('gmn', 's2v'):
        if not any(r['model'] == model and r['input_variant'] == variant
                   and r.get('synthetic_only') is False
                   and r.get('actual_loader_train_validation_inference') is True
                   and r.get('epoch_resume_all_variables_exact') is True
                   and r.get('sampler_rng_exact') is True for r in neural):
            raise ValueError('Missing actual-input neural smoke evidence')
    asm = read(ROOT / 'reports/FRESH_ASM_REAL_INPUT_GATES.json')
    if not any(r['variant'] == variant and r['dimension'] == 200
               and r['train_epochs'] == 10 and r['inference_epochs'] == 10
               and r['functions'] > 0 for r in asm):
        raise ValueError('Missing actual-input Asm2vec smoke evidence')
    fuzzy = read(ROOT / 'reports/FUZZY_VALIDATION.json')
    for method in ('catalog', 'fss'):
        if (fuzzy[method].get('one_two_exact_except_timing') is not True
                or fuzzy[method].get('upstream_signature_reference_exact', 0) < 1):
            raise ValueError('Missing upstream fuzzy validation evidence')
    write(output / 'fresh_protocol_audit.json', audit)
    evidence = {name: digest(ROOT / 'reports' / name) for name in
                ('FRESH_REAL_INPUT_MODEL_GATES.json', 'FRESH_ASM_REAL_INPUT_GATES.json', 'FUZZY_VALIDATION.json')}
    gate = {'execution_provenance': execution_provenance(),
            'formal_ready': True, 'provenance_policy': 'fresh-binaries-ida9.4-v1.2',
            'fresh_data_proof': proof, 'input_fingerprint': fingerprint(proof),
            'fresh_protocol_audit_sha256': digest(output / 'fresh_protocol_audit.json'),
            'implementation_smoke_evidence': evidence,
            'smoke_scope': 'fresh actual-input implementation tests, not full fresh-dataset completion',
            'variant': variant}
    write(output / 'model_gate.json', gate)
    return gate


def collect_results():
    from rell.results import collect
    collect()


def run_model_session(command, log, session):
    """Keep each model alive independently of its supervising queue."""
    log.parent.mkdir(parents=True, exist_ok=True)
    script, exitfile = log.with_suffix('.sh'), log.with_suffix('.exit')
    def active():
        return subprocess.run(['tmux', 'has-session', '-t', session],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if not active():
        if exitfile.exists():
            exitfile.rename(exitfile.with_name(exitfile.name + '.previous.' + str(time.time_ns())))
        body = ('#!/usr/bin/env bash\ncd ' + shlex.quote(str(ROOT)) + '\n' +
                shlex.join(command) + ' >> ' + shlex.quote(str(log)) + ' 2>&1\n' +
                'rc=$?\necho "$rc" > ' + shlex.quote(str(exitfile) + '.tmp') + '\n' +
                'mv ' + shlex.quote(str(exitfile) + '.tmp') + ' ' + shlex.quote(str(exitfile)) + '\nexit "$rc"\n')
        script.write_text(body)
        subprocess.run(['tmux', 'new-session', '-d', '-s', session,
                        'bash ' + shlex.quote(str(script))], cwd=ROOT, check=True)
    while active():
        time.sleep(30)
    if not exitfile.exists() or exitfile.read_text().strip() != '0':
        raise RuntimeError('Model session failed or interrupted: ' + session + '; see ' + str(log))


def queue(args):
    """Wait once for full analysis, then isolate each variant/method failure."""
    if not args.workers or not args.license_slots or not args.ida_dir:
        raise ValueError('Queue requires explicit workers, license slots and IDA directory')
    exits = {v: ROOT / 'artifacts/logs' / f'fresh_{v}_flowchart.exit' for v in VARIANTS}
    while not all(path.exists() for path in exits.values()):
        print('Waiting for all full flowchart processes to finish before feature workers', flush=True)
        time.sleep(30)
    status = {}
    status_path = ROOT / 'runs/fresh/queue_status.json'
    def save():
        status_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_path)
    ready = []
    for variant in VARIANTS:
        state = status[variant] = {'stages': {}, 'methods': {}}
        if exits[variant].read_text().strip() != '0':
            state['error'] = 'Full flowchart extraction failed; independent variants continue'
            save()
            continue
        output = ROOT / 'runs/fresh' / variant
        base = [sys.executable, '-m', 'rell.fresh_pipeline', '--variant', variant]
        stages = [
            ('prepare', ['--source-manifest', str(ROOT / 'artifacts' / f'ida_{variant}_manifest.json'), '--seed', str(args.seed)]),
            ('extract', ['--workers', str(args.workers), '--license-slots', str(args.license_slots),
                         '--memory-gib', str(args.memory_gib), '--ida-dir', str(args.ida_dir)]),
            ('aggregate', []), ('audit', [])]
        for stage, extra in stages:
            try:
                run(base + ['--stage', stage] + extra, output / 'logs' / (stage + '.log'))
                state['stages'][stage] = 'complete'
            except Exception as exc:
                state['stages'][stage] = {'error': repr(exc)}
                break
            finally:
                save()
        else:
            ready.append(variant)
    # Data phase is complete for every viable variant before model work begins.
    def model_job(variant, method):
        output = ROOT / 'runs/fresh' / variant
        command = [sys.executable, '-m', 'rell.fresh_pipeline', '--variant', variant,
                   '--stage', 'models', '--method', method, '--gate-report', str(output / 'model_gate.json'),
                   '--model-cpus', str(args.model_cpus), '--model-memory', args.model_memory]
        log = output / 'logs' / ('queue_' + method + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        run_model_session(command, log, 'rell-fresh-' + variant + '-' + method)
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(model_job, variant, method): (variant, method)
                 for variant in ready for method in ('catalog1', 'fss', 'gmn', 's2v-opc', 'asm2vec')}
        for future in as_completed(tasks):
            variant, method = tasks[future]
            try:
                future.result()
                status[variant]['methods'][method] = 'complete'
            except Exception as exc:
                status[variant]['methods'][method] = {'error': repr(exc)}
            finally:
                save()
            try:
                collect_results()
            except Exception as exc:
                status[variant]['collection_error'] = repr(exc)
                save()
    if any('error' in s or len(s['methods']) != 5 or any(v != 'complete' for v in s['methods'].values())
           for s in status.values()):
        raise RuntimeError('Fresh queue has failures; see ' + str(status_path))


def main(argv=None):
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--variant', choices=VARIANTS)
    p.add_argument('--stage', choices=['prepare', 'extract', 'aggregate', 'proof', 'audit', 'models', 'queue'], required=True)
    p.add_argument('--source-manifest', type=Path)
    p.add_argument('--method', choices=['gmn', 's2v-opc', 'asm2vec', 'catalog1', 'fss'])
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--workers', type=int)
    p.add_argument('--license-slots', type=int)
    p.add_argument('--memory-gib', type=float, default=5)
    p.add_argument('--ida-dir', type=Path)
    p.add_argument('--gate-report', type=Path)
    p.add_argument('--model-cpus', type=int, default=4)
    p.add_argument('--model-memory', default='48g')
    a = p.parse_args(argv)
    if a.model_cpus < 1 or a.memory_gib <= 0:
        p.error('Resource limits must be positive')
    if a.stage == 'queue':
        queue(a)
        return
    if not a.variant:
        p.error('--variant required outside queue stage')
    output = ROOT / 'runs/fresh' / a.variant
    extracted = ROOT / 'data/ida/fresh' / a.variant
    if a.stage == 'prepare':
        if not a.source_manifest:
            p.error('--source-manifest required')
        prepare(extracted, a.source_manifest, output, a.variant, a.seed)
    elif a.stage == 'extract':
        # All three full analyses must finish before another worker pool starts.
        for variant in VARIANTS:
            exitfile = ROOT / 'artifacts/logs' / f'fresh_{variant}_flowchart.exit'
            if not exitfile.exists():
                raise ValueError('Full flowchart queue must finish before feature extraction')
        if (ROOT / 'artifacts/logs' / f'fresh_{a.variant}_flowchart.exit').read_text().strip() != '0':
            raise ValueError('This variant full flowchart extraction failed')
        if not a.workers or not a.license_slots or not a.ida_dir:
            p.error('--workers, --license-slots, --ida-dir required')
        for split in SPLITS:
            command = [sys.executable, '-m', 'rell.ida', '--manifest', str(output / 'manifests' / (split + '.json')),
                       '--output', str(extracted / 'features' / split), '--stage', 'all', '--extractors',
                       'disasm', 'numerical', 'fss', '--workers', str(a.workers), '--license-slots', str(a.license_slots),
                       '--memory-gib', str(a.memory_gib), '--ida-dir', str(a.ida_dir)]
            if a.variant != 'original':
                command.append('--require-mapped-identities')
            run(command, output / 'logs' / ('extract_' + split + '.log'))
    elif a.stage == 'aggregate':
        for split in SPLITS:
            aggregate(output / 'protocol', output / 'manifests' / (split + '.json'),
                      extracted / 'features' / split, output / 'features' / split, a.variant, split, a.workers or 1)
    elif a.stage == 'audit':
        audit_gate(output, a.variant)
    elif a.stage == 'proof':
        print(json.dumps(data_proof(output), indent=2))
    else:
        if not a.gate_report or not a.method:
            p.error('--gate-report and --method required')
        with exclusive(output / ('model_' + a.method + '.lock')):
            models(output, a.gate_report, a.model_cpus, a.model_memory, a.method)


if __name__ == '__main__':
    main()
