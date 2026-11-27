"""Export per-function inputs for CLAP (IDA assembly, CLAP's own format) and DEJINA (Hex-Rays pseudo-code) from the
fresh IDA 9.4 IDBs, for the matched common test pool (539,595 rows; full_pool_index = row of the full Oc test pool).

Variants: original (original binaries), Oc / O0 (.re). Every IDB is opened from a private reflink copy.
Symbols are stripped in the copy before export, emulating a stripped binary (DEJINA was trained on stripped
binaries; ReLL's Oc IR and the Qwen asm text carry no symbol names either): every user/symbol-table name is
deleted except imports (extern/PLT/GOT segments), thunks and FLIRT library functions; IDA's auto names stay.

  plan    write jobs/<variant>.json: one job per IDB with its (full_pool_index, fva) list
  run     run jobs in parallel worker processes (timeout per IDB); output out/<mode>_<variant>/<job>.jsonl
          one line per function: {"i": full_pool_index, "fva": "0x..", "asm": {...}} or {"i", "fva", "code"}
  worker  (internal) one IDB
Resumable: finished functions are skipped on rerun; a function that hung (timeout) is recorded as failed.
usage: extract.py plan | run --mode asm|pseudo --variant original|Oc|O0 [--workers 20] [--timeout 5400]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODEX = Path('/artifact/rell/baseline/binary_function_similarity_rell')
FRESH = {'original': CODEX / 'data/ida/fresh/original', 'Oc': CODEX / 'data/ida/fresh/Oc',
         'O0': HERE.parent / 'baseline_O0/work/data/ida/fresh/O0'}
VERIFIED = {'Oc': CODEX / 'runs/compiler_subset/Oc_verified_functions.csv',
            'O0': HERE.parent / 'baseline_O0/work/runs/compiler_subset/O0_verified_functions.csv'}
POOL_KEYS = CODEX / 'runs/compiler_subset/coverage/catalog_eligible_common_keys.parquet'
TALOS = Path('/home/user/Dataset-1-ReLL/Dataset-1-talos-common-test.csv')
IDADIR = '/home/user/ida-pro-9.4'
PY = '/artifact/rell/.venv/bin/python'
KEEP_SEGMENTS = {'extern', '.plt', '.plt.got', '.plt.sec', '.got', '.got.plt', '.idata', '.MIPS.stubs', '.pltgot'}


def fresh_idb(variant, idb_path):
    d = FRESH[variant] / hashlib.sha256(idb_path.encode()).hexdigest()[:20]
    att = Path(json.loads((d / 'complete.json').read_text())['attempt'])
    idbs = sorted(att.glob('*.i64'))
    assert len(idbs) == 1, (variant, idb_path, idbs)
    return str(idbs[0])


def plan():
    import pandas as pd
    keys = pd.read_parquet(POOL_KEYS)
    talos = pd.read_csv(TALOS)
    talos['bin'] = talos.idb_path.str.slice(len('IDBs/Dataset-1/'), -len('.i64'))
    orig = keys.merge(talos[['bin', 'func_name', 'idb_path', 'fva']], left_on=['bin', 'function_name'],
                      right_on=['bin', 'func_name'], how='left')
    assert orig.fva.notna().all() and len(orig) == len(keys), 'original identity join incomplete'
    tables = {'original': orig[['full_pool_index', 'idb_path', 'fva']]}
    for v, p in VERIFIED.items():
        t = pd.read_csv(p)
        tables[v] = t[t.full_pool_index.isin(keys.full_pool_index)]
    (HERE / 'jobs').mkdir(exist_ok=True)
    for v, t in tables.items():
        jobs = []
        for idb_path, g in t.groupby('idb_path', sort=True):
            jobs.append({'name': Path(idb_path).stem, 'idb_path': idb_path, 'idb': fresh_idb(v, idb_path),
                         'funcs': [[int(i), int(str(f), 16)] for i, f in zip(g.full_pool_index, g.fva)]})
        (HERE / 'jobs' / f'{v}.json').write_text(json.dumps(jobs))
        print(v, 'rows', len(t), 'idbs', len(jobs), flush=True)


def strip_names(keep=None):
    """Original binary (keep=None): keep names in import segments, thunks and FLIRT library functions; return them.
    .re (relocatable object): keep exactly the original binary's kept names, also as the lifter's '.name' import
    wrappers; every other user name goes, including extern symbols of functions that were not lifted."""
    import ida_bytes
    import ida_funcs
    import ida_name
    import ida_segment
    import idautils
    removed, kept = 0, set()
    for ea, name in list(idautils.Names()):
        if not ida_bytes.has_user_name(ida_bytes.get_flags(ea)):
            continue  # IDA auto names (aString, dword_, ...) exist in stripped binaries too
        if keep is None:
            seg = ida_segment.getseg(ea)
            f = ida_funcs.get_func(ea)
            if (seg is not None and ida_segment.get_segm_name(seg) in KEEP_SEGMENTS) or (
                    f is not None and f.start_ea == ea and f.flags & (ida_funcs.FUNC_THUNK | ida_funcs.FUNC_LIB)):
                kept.add(name)
                continue
        elif name in keep or name.lstrip('.') in keep:
            continue
        if ida_name.set_name(ea, '', ida_name.SN_NOWARN):
            removed += 1
    return removed, kept


def worker(job_file):
    job = json.loads(Path(job_file).read_text())
    out, mode = Path(job['out']), job['mode']
    done = set()
    if out.exists():
        done = {json.loads(line)['i'] for line in out.read_text().splitlines() if line.strip()}
    todo = [f for f in job['funcs'] if f[0] not in done]
    if not todo:
        return
    tmp = tempfile.mkdtemp(prefix='cd_', dir=job['tmp'])
    try:
        local = os.path.join(tmp, os.path.basename(job['idb']))
        subprocess.run(['cp', '--reflink=auto', job['idb'], local], check=True)
        import idapro  # noqa: F401
        idapro.open_database(local, False)
        import ida_hexrays
        import ida_lines
        sys.path.insert(0, str(HERE / 'src/CLAP/scripts'))
        from process_asm import get_assembly_by_ea  # CLAP's own extraction (rebase -> INSTR<n>)
        keep_file = HERE / 'out' / 'keep_names' / f'{job["name"]}.json'
        if job['variant'] in ('original', 'cu_original'):
            removed, kept = strip_names()
            keep_file.parent.mkdir(parents=True, exist_ok=True)
            keep_file.write_text(json.dumps(sorted(kept)))
        else:
            removed, _ = strip_names(set(json.loads(keep_file.read_text())))  # run the original variant first
        if mode == 'pseudo':
            assert ida_hexrays.init_hexrays_plugin()
            ida_hexrays.clear_cached_cfuncs()
        cur = Path(str(out) + '.current')
        with open(out, 'a') as fh:
            for i, ea in todo:
                if cur.exists() and int(cur.read_text()) == i:  # hung here last time
                    fh.write(json.dumps({'i': i, 'fva': hex(ea), 'failed': 'timeout'}) + '\n')
                    fh.flush()
                    cur.unlink()
                    continue
                cur.write_text(str(i))
                rec = {'i': i, 'fva': hex(ea)}
                try:
                    if mode == 'asm':
                        rec['asm'] = get_assembly_by_ea(ea)['asm']
                    else:
                        cf = ida_hexrays.decompile(ea, ida_hexrays.hexrays_failure_t(), ida_hexrays.DECOMP_NO_CACHE)
                        rec['code'] = ida_lines.tag_remove(str(cf)).strip()
                except Exception as e:  # noqa: BLE001
                    rec['failed'] = repr(e)[:200]
                fh.write(json.dumps(rec) + '\n')
                fh.flush()
            if cur.exists():
                cur.unlink()
        print(json.dumps({'job': job['name'], 'names_removed': removed, 'n': len(todo)}), flush=True)
        idapro.close_database(False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(mode, variant, workers, timeout):
    jobs = json.loads((HERE / 'jobs' / f'{variant}.json').read_text())
    odir = HERE / 'out' / f'{mode}_{variant}'
    jdir = HERE / 'out' / f'{mode}_{variant}.jobs'
    tmp = HERE / 'tmp'
    for d in (odir, jdir, tmp):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, IDADIR=IDADIR, PYTHONPATH=f'{IDADIR}/idalib/python', CUDA_VISIBLE_DEVICES='')
    jobs.sort(key=lambda j: -os.path.getsize(j['idb']))  # biggest first

    def one(job):
        out = odir / f'{job["name"]}.jsonl'
        jf = jdir / f'{job["name"]}.json'
        jf.write_text(json.dumps(dict(job, out=str(out), mode=mode, tmp=str(tmp), variant=variant)))
        for attempt in range(20):  # each timeout skips the hung function
            n_done = sum(1 for _ in open(out)) if out.exists() else 0
            if n_done >= len(job['funcs']):
                return 'ok'
            try:
                r = subprocess.run(['nice', PY, __file__, 'worker', str(jf)], env=env, timeout=timeout,
                                   capture_output=True, text=True)
                if r.returncode:
                    (jdir / f'{job["name"]}.err').write_text(r.stdout[-4000:] + r.stderr[-4000:])
            except subprocess.TimeoutExpired:
                pass
        return 'incomplete'

    start = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for k, res in enumerate(ex.map(one, jobs), 1):
            if k % 20 == 0 or res != 'ok':
                print(f'{time.strftime("%H:%M")} {k}/{len(jobs)} {res} ({time.time() - start:.0f}s)', flush=True)
    print('done', mode, variant, flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'worker':
        worker(sys.argv[2])
        sys.exit(0)
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['plan', 'run'])
    p.add_argument('--mode', choices=['asm', 'pseudo'])
    p.add_argument('--variant', choices=['original', 'Oc', 'O0', 'cu_original', 'cu_Oc'])
    p.add_argument('--workers', type=int, default=20)
    p.add_argument('--timeout', type=int, default=5400)
    a = p.parse_args()
    plan() if a.cmd == 'plan' else run(a.mode, a.variant, a.workers, a.timeout)
