"""Bounded, restartable IDA 9.4 extraction from binaries or copied reference IDBs.

Manifest: JSON array of {path, idb_path, fvas?}. idb_path is the stable author
protocol identity, distinct from the local binary/IDB path and actual CPU arch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import importlib.metadata
import platform
import json
import os
from pathlib import Path
import shutil
import signal
import threading
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def code_digest(root=ROOT):
    h = hashlib.sha256()
    files = list((root / 'IDA_scripts').rglob('*.py'))
    files += list((root / 'Models/Catalog1').rglob('*.py'))
    files += list((root / 'Models/functionsimsearch/IDA_fss').rglob('*.py'))
    files += list((root / 'rell').glob('ida*.py'))
    files += list((root / 'Models/Catalog1/catalog1').glob('*.c'))
    files += list((root / 'Models/Catalog1/catalog1').glob('*.h'))
    files += list((root / 'Models/Catalog1/catalog1/bin').glob('*.so'))
    for p in sorted(files):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def valid_complete(marker, fingerprint):
    try:
        complete = json.loads(marker.read_text())
        if complete['fingerprint'] != fingerprint:
            return None
        for output, sha in complete['outputs'].items():
            if digest(output) != sha:
                return None
        return complete
    except (OSError, ValueError, KeyError):
        return None


def run_one(item, args, version):
    if args.stop_requested.is_set() or (args.output / 'STOP').exists():
        return {'status': 'stopped', 'idb_path': item['idb_path']}
    source = Path(item['path']).resolve(strict=True)
    identity = item['idb_path']
    key = hashlib.sha256(identity.encode()).hexdigest()[:20]
    job = args.output / key
    job.mkdir(parents=True, exist_ok=True)
    settings = {'source': str(source), 'source_sha256': digest(source),
                'idb_path': identity, 'fvas': item.get('fvas'), 'stage': args.stage,
                'extractors': item.get('extractors', args.extractors),
                'identity_path': str(Path(item['identity_path']).resolve()) if item.get('identity_path') else None,
                'identity_sha256': digest(item['identity_path']) if item.get('identity_path') else None,
                'variant': item.get('variant'), 'require_mapped_identities': args.require_mapped_identities,
                'auto_analysis': not args.reference_idb, 'signature_sizes': args.signature_sizes,
                'memory_gib': args.memory_gib,
                'code': version, 'ida_dir': str(args.ida_dir.resolve()),
                'python': platform.python_version(),
                'capstone': importlib.metadata.version('capstone'),
                'ida_library_sha256': args.ida_library_sha256,
                'capstone_library_sha256': args.capstone_library_sha256}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    marker = job / 'complete.json'
    cached = valid_complete(marker, fingerprint)
    if cached:
        return {**cached, 'cached': True}
    attempt = job / ('attempt-' + uuid.uuid4().hex[:12])
    attempt.mkdir()
    local_input = attempt / source.name
    shutil.copyfile(source, local_input)
    config = {'input': str(local_input), 'output': str(attempt / 'outputs'),
              'result': str(attempt / 'result.json'), **settings}
    config_path = attempt / 'config.json'
    config_path.write_text(json.dumps(config, indent=2))
    env = dict(os.environ)
    env.update(IDADIR=str(args.ida_dir.resolve()), CUDA_VISIBLE_DEVICES='',
               NVIDIA_VISIBLE_DEVICES='void', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONHASHSEED='0')
    env['PYTHONPATH'] = str(args.idalib_python.resolve())
    if args.capstone_library_dir:
        env['LD_LIBRARY_PATH'] = str(args.capstone_library_dir.resolve()) + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    log = attempt / 'worker.log'
    start = time.monotonic()
    try:
        with log.open('w') as out:
            proc = subprocess.run([sys.executable, str(args.source_snapshot / 'rell/ida_worker.py'), str(config_path)],
                                  stdout=out, stderr=subprocess.STDOUT, env=env,
                                  cwd=attempt, timeout=args.timeout)
        result = json.loads((attempt / 'result.json').read_text()) if (attempt / 'result.json').exists() else {}
        # Never promote swallowed extractor errors to success.
        warning = '[!]' in log.read_text(errors='replace')
        if proc.returncode or result.get('status') != 'complete' or warning:
            raise RuntimeError(f'worker rc={proc.returncode}, result={result.get("status")}, extractor_error={warning}')
        outputs = {str(p): digest(p) for p in (attempt / 'outputs').iterdir() if p.is_file()}
        if not outputs:
            raise RuntimeError('Worker produced no output files')
        complete = {'status': 'complete', 'fingerprint': fingerprint, 'settings': settings,
                    'outputs': outputs, 'attempt': str(attempt), 'measurements': result}
        temp = job / ('complete-' + uuid.uuid4().hex + '.tmp')
        temp.write_text(json.dumps(complete, indent=2))
        os.replace(temp, marker)
        return complete
    except Exception as exc:
        failure = {'status': 'failed', 'idb_path': identity, 'error': repr(exc),
                   'attempt': str(attempt), 'wall_seconds': time.monotonic() - start}
        (attempt / 'failure.json').write_text(json.dumps(failure, indent=2))
        return failure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ida-dir', type=Path, default=os.environ.get('IDADIR'))
    parser.add_argument('--idalib-python', type=Path)
    parser.add_argument('--capstone-library-dir', type=Path,
                        default=os.environ.get('CAPSTONE_LIBRARY_DIR', str(ROOT / 'artifacts/vendor/capstone-3.0.4')))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--license-slots', type=int, default=1,
                        help='Confirmed permitted simultaneous IDA processes (default one).')
    parser.add_argument('--memory-gib', type=float, default=16,
                        help='Per-worker virtual memory ceiling (GiB); failure is reported, never skipped.')
    parser.add_argument('--timeout', type=float, default=3600)
    parser.add_argument('--stage', choices=['flowchart', 'all'], default='flowchart')
    parser.add_argument('--extractors', nargs='+', choices=['disasm', 'numerical', 'catalog1', 'fss'],
                        default=['disasm', 'numerical', 'catalog1', 'fss'],
                        help='Features needed for this job; algorithms and requested function coverage are unchanged.')
    parser.add_argument('--signature-sizes', type=int, nargs='+', default=[16, 32, 64, 128])
    parser.add_argument('--require-mapped-identities', action='store_true',
                        help='Require per-input original-name audit; select only exact mapped function identities.')
    parser.add_argument('--reference-idb', action='store_true',
                        help='Open copied upstream fixture IDBs without rerunning autoanalysis.')
    args = parser.parse_args(argv)
    if not args.ida_dir:
        parser.error('--ida-dir or IDADIR is required')
    if args.workers < 1 or args.workers > args.license_slots:
        parser.error('workers must be positive and no greater than confirmed license slots')
    args.idalib_python = args.idalib_python or args.ida_dir / 'idalib/python'
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    items = json.loads(args.manifest.read_text())
    if not isinstance(items, list) or not items:
        parser.error('Manifest must be a nonempty JSON array')
    if args.require_mapped_identities and any(not x.get('identity_path') or x.get('variant') not in ('Oc', 'O3') for x in items):
        parser.error('Every mapped input requires identity_path and variant Oc/O3')
    identities = [x['idb_path'] for x in items]
    if any(set(x.get('extractors', args.extractors)) - {'disasm', 'numerical', 'catalog1', 'fss'} for x in items):
        parser.error('Unknown per-input extractor')
    if len(set(identities)) != len(identities):
        parser.error('Duplicate idb_path identities in manifest')
    args.ida_library_sha256 = digest(args.ida_dir / 'libidalib.so')
    capstone_lib = args.capstone_library_dir / 'libcapstone.so'
    args.capstone_library_sha256 = digest(capstone_lib) if capstone_lib.exists() else None
    version = code_digest()
    args.source_snapshot = args.output / ('source-' + version[:16])
    args.source_snapshot.mkdir(exist_ok=True)
    source_files = list((ROOT / 'IDA_scripts').rglob('*.py'))
    source_files += list((ROOT / 'Models/Catalog1').rglob('*.py'))
    source_files += list((ROOT / 'Models/functionsimsearch/IDA_fss').rglob('*.py'))
    source_files += list((ROOT / 'rell').glob('ida*.py'))
    source_files += list((ROOT / 'Models/Catalog1/catalog1').glob('*.c'))
    source_files += list((ROOT / 'Models/Catalog1/catalog1').glob('*.h'))
    source_files += list((ROOT / 'Models/Catalog1/catalog1/bin').glob('*.so'))
    for source in source_files:
        target = args.source_snapshot / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
    if code_digest(args.source_snapshot) != version:
        parser.error('Source changed while snapshotting; retry')
    started = time.monotonic()
    args.stop_requested = threading.Event()
    def request_stop(signum, frame):
        args.stop_requested.set()
        print('Stop requested: waiting for active IDA workers; pending inputs will be preserved for resume.', file=sys.stderr, flush=True)
    old_handlers = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, x, args, version) for x in sorted(items, key=lambda x: x['idb_path'])]
        results = []
        for i, future in enumerate(futures):
            try:
                result = future.result()
            except Exception as exc:
                result = {'status': 'failed', 'error': repr(exc)}
            results.append(result)
            print(json.dumps({'done': i + 1, 'total': len(items), **{k: result[k] for k in ['status', 'idb_path', 'cached', 'error'] if k in result}}), flush=True)
    for sig, handler in old_handlers.items():
        signal.signal(sig, handler)
    summary = {'wall_seconds': time.monotonic() - started, 'workers': args.workers,
               'success': sum(r['status'] == 'complete' for r in results), 'total': len(items), 'jobs': results}
    summary_path = args.output / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent=2))
    if summary['success'] != len(items):
        return 1
    # Publish a complete CSV only after all binaries succeed; never silently skip failures.
    csv_names = ['flowchart.csv']
    if all(x.get('identity_path') for x in items):
        csv_names.append('flowchart_mapped.csv')
    for csv_name in csv_names:
        merged = args.output / (csv_name + '.tmp')
        with merged.open('w') as target:
            writer = None
            for result in results:
                p = Path(result['attempt']) / 'outputs' / csv_name
                with p.open() as f:
                    reader = csv.DictReader(f)
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
        os.replace(merged, args.output / csv_name)
    return 0


if __name__ == '__main__':
    sys.exit(main())
