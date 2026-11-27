"""One isolated idalib process; never import this in the orchestration process."""
from __future__ import annotations

import importlib.util
import json
import os
import resource
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def load(relative):
    path = ROOT / relative
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(config_path):
    config = json.loads(Path(config_path).read_text())
    started = time.monotonic()
    sys.path.insert(0, str(ROOT))
    from rell.ida import code_digest
    if code_digest() != config['code']:
        raise RuntimeError('Extractor source changed after job fingerprint; retry with current code')
    limit = int(config['memory_gib'] * 1024 ** 3)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import idapro
    import ida_auto
    import ida_ida
    import idaapi
    import idautils

    result = {'status': 'failed', 'input': config['input'], 'idb_path': config['idb_path']}
    opened = False
    try:
        rc = idapro.open_database(config['input'], config['auto_analysis'])
        if rc != 0:
            raise RuntimeError(f'IDA open_database returned {rc}')
        opened = True
        if config['auto_analysis'] and not ida_auto.auto_wait():
            raise RuntimeError('IDA autoanalysis did not complete')
        result['load_analysis_seconds'] = time.monotonic() - started
        result['ida_version'] = idapro.get_library_version()
        result['processor'] = ida_ida.inf_get_procname()
        result['bitness'] = 64 if ida_ida.inf_is_64bit() else 32
        result['function_count'] = len(list(idautils.Functions()))
        out = Path(config['output'])
        out.mkdir(exist_ok=True)
        key = config['idb_path']
        flow = load('IDA_scripts/IDA_flowchart/IDA_flowchart.py')
        flow.analyze_functions(key, str(out / 'flowchart.csv'))
        from rell.ida_identity import map_elf_identities
        identities = map_elf_identities(config['input'], config.get('identity_path'), config.get('variant'))
        (out / 'identity.json').write_text(json.dumps(identities, indent=2))
        if config.get('identity_path'):
            import csv
            with (out / 'flowchart.csv').open() as source, (out / 'flowchart_mapped.csv').open('w') as target:
                reader = csv.DictReader(source)
                writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    if row['fva'] in identities['accepted']:
                        row['func_name'] = identities['accepted'][row['fva']]
                        writer.writerow(row)
        # This inventory preserves names for mapping audit, including rejected small functions.
        with (out / 'functions.json').open('w') as f:
            json.dump([{'fva': hex(ea), 'name': idaapi.get_func_name(ea),
                        'bb_num': len(list(idaapi.FlowChart(idaapi.get_func(ea))))}
                       for ea in idautils.Functions()], f)
        if config['stage'] == 'all':
            fvas = config.get('fvas')
            if fvas is None:
                import csv
                selection_csv = 'flowchart_mapped.csv' if config.get('require_mapped_identities') else 'flowchart.csv'
                with (out / selection_csv).open() as f:
                    fvas = [int(row['fva'], 16) for row in csv.DictReader(f)]
            fvas = [int(x, 0) if isinstance(x, str) else x for x in fvas]
            if len(set(fvas)) != len(fvas):
                raise ValueError('Duplicate requested function addresses')
            missing = [hex(x) for x in fvas if idaapi.get_func(x) is None or idaapi.get_func(x).start_ea != x]
            if missing:
                raise ValueError(f'Requested function addresses absent: {missing[:20]}')
            result['selected_function_count'] = len(fvas)
            extractors = config.get('extractors', ['disasm', 'numerical', 'catalog1', 'fss'])
            if 'disasm' in extractors:
                disasm = load('IDA_scripts/IDA_acfg_disasm/IDA_acfg_disasm.py')
                disasm.run_acfg_disasm(key, fvas, str(out))
            if 'numerical' in extractors:
                features = load('IDA_scripts/IDA_acfg_features/IDA_acfg_features.py')
                features.run_acfg_features(key, fvas, str(out))
            if 'catalog1' in extractors:
                catalog = load('Models/Catalog1/IDA_catalog1.py')
                for size in config['signature_sizes']:
                    catalog.run_catalog1(key, fvas, size, str(out / f'catalog1_{size}.csv'))
            if 'fss' in extractors:
                fss = load('Models/functionsimsearch/IDA_fss/IDA_fss.py')
                fss.run_fss(key, fvas, str(out), True)
            # Upstream catches individual errors: partial extraction is an infrastructure failure.
            for p in out.glob('*_*.json'):
                payload = json.loads(p.read_text())[key]
                actual = {x for x in payload if x != 'arch'}
                if actual != {hex(x) for x in fvas}:
                    raise RuntimeError(f'Incomplete extraction in {p.name}: {len(actual)}/{len(fvas)}')
            import csv
            for p in out.glob('catalog1_*.csv'):
                with p.open() as f:
                    rows = list(csv.DictReader(f))
                if [r['address'] for r in rows] != [hex(x) for x in fvas]:
                    raise RuntimeError(f'Incomplete Catalog1 extraction: {p.name}')
        if code_digest() != config['code']:
            raise RuntimeError('Extractor source changed during extraction')
        result['status'] = 'complete'
        result['extraction_seconds'] = time.monotonic() - started - result['load_analysis_seconds']
    except BaseException as exc:
        result['error'] = repr(exc)
        traceback.print_exc()
    finally:
        if opened:
            idapro.close_database(True)
        result['wall_seconds'] = time.monotonic() - started
        result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        Path(config['result']).write_text(json.dumps(result, indent=2))
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1]))
