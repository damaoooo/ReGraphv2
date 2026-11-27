"""DEJINA: export Hex-Rays pseudo-code (tag_remove(str(cfunc)), DECOMP_NO_CACHE) for the test-pool functions from
the S2 IDA databases (Lumina off), the same way as the 10-31 export (clap_dejina/extract.py --mode pseudo) and with the
same symbol stripping as the CLAP export (clap_export.py):
  original: delete every user name except names in import segments (extern/PLT/GOT), thunks and FLIRT library
            functions; the kept names are saved per binary (keep/<dataset>/<key>.json);
  Oc (.re): delete every user name except exactly the original binary's kept names (also as '.name' import wrappers).
  -> run phase original for a dataset before phase Oc (or pass --keep-dir with the CLAP export's keep/ directory).
Databases are opened without re-analysis (open_database(db, False)) from a private copy and never saved.

Hex-Rays can hang on single functions (e.g. clang -O0 expanded rotates in SM3). Each binary runs in its own idalib
process that appends one line per function and marks the function it is working on (<key>.current); a watchdog kills
the process when one function exceeds --func-timeout; that function is recorded as failed ("timeout") and the process
is restarted (fresh database copy) for the remaining functions.

  run <phase original|Oc> <plan.json> <idbs dir of the group> <out dir> [--workers N] [--tmp DIR]
      [--func-timeout S] [--open-timeout S] [--keep-dir DIR]
      plan.json: {"<shard>": {"<key>": {"idb_path": ..., "dataset": ..., "funcs": [[pool_row, ea], ...]}}}
      Output <out>/<phase>/<shard>.jsonl, one line per function:
      {"dataset", "variant", "key", "i" (pool row), "fva", "code" | "failed"}. Resumable per binary.
  worker <job.json>   (internal)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KEEP_SEGMENTS = {'extern', '.plt', '.plt.got', '.plt.sec', '.got', '.got.plt', '.idata', '.MIPS.stubs', '.pltgot'}
MAX_ATTEMPTS = 50  # restarts per binary after hung functions; each restart skips the hung function


def strip_names(keep=None):
    """Identical to clap_dejina/extract.py and clap_export.py strip_names."""
    import ida_bytes
    import ida_funcs
    import ida_name
    import ida_segment
    import idautils
    removed, kept = 0, set()
    for ea, name in list(idautils.Names()):
        if not ida_bytes.has_user_name(ida_bytes.get_flags(ea)):
            continue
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
    part = Path(job['part'])
    cur = Path(job['current'])
    import idapro
    rc = idapro.open_database(job['db'], False)
    if rc != 0:
        raise RuntimeError(f'open_database returned {rc}')
    import ida_hexrays
    import ida_lines
    keep_file = Path(job['keep'])
    if job['variant'] == 'original' and not keep_file.exists():
        removed, kept = strip_names()
        keep_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = keep_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(sorted(kept)))
        tmp.replace(keep_file)
    elif job['variant'] == 'original':  # restart after a hang: strip exactly like the first attempt
        removed, _ = strip_names()
    else:
        removed, _ = strip_names(set(json.loads(keep_file.read_text())))
    assert ida_hexrays.init_hexrays_plugin(), 'Hex-Rays decompiler not available'
    ida_hexrays.clear_cached_cfuncs()
    done = set()
    if part.exists():
        done = {json.loads(l)['i'] for l in part.read_text().splitlines() if l.strip()}
    with open(part, 'a') as fh:
        for i, ea in job['funcs']:
            if i in done:
                continue
            cur.write_text(str(i))
            if os.environ.get('DEJINA_TEST_HANG_ROW') == str(i):  # test hook only: simulate a Hex-Rays hang
                time.sleep(10 ** 6)
            rec = {'dataset': job['dataset'], 'variant': job['variant'], 'key': job['key'], 'i': i, 'fva': hex(ea)}
            try:
                cf = ida_hexrays.decompile(ea, ida_hexrays.hexrays_failure_t(), ida_hexrays.DECOMP_NO_CACHE)
                if cf is None:
                    raise RuntimeError('decompile returned None')
                rec['code'] = ida_lines.tag_remove(str(cf)).strip()
            except Exception as e:  # noqa: BLE001
                rec['failed'] = repr(e)[:200]
            fh.write(json.dumps(rec) + '\n')
            fh.flush()
    cur.unlink(missing_ok=True)
    print(json.dumps({'key': job['key'], 'variant': job['variant'], 'names_removed': removed}), flush=True)
    idapro.close_database(False)


def run(a):
    plan = json.loads(Path(a.plan).read_text())
    odir = Path(a.out) / a.phase
    odir.mkdir(parents=True, exist_ok=True)
    keep_root = Path(a.keep_dir) if a.keep_dir else Path(a.out) / 'keep'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    for shard, binaries in sorted(plan.items()):
        final = odir / f'{shard}.jsonl'
        if final.exists():
            continue
        parts = odir / f'{shard}.parts'
        parts.mkdir(exist_ok=True)
        todo = {k: v for k, v in binaries.items() if not (parts / f'{k}.done').exists()}
        tmp = Path(tempfile.mkdtemp(prefix=f'dejina_{shard}_', dir=a.tmp))
        try:
            if todo:
                members = tmp / 'members.txt'
                members.write_text(''.join(f'{k}.i64\n' for k in todo))
                subprocess.run(['tar', '-I', 'zstd', '-xf', str(Path(a.idbs) / f'{shard}.tar.zst'), '-C', str(tmp),
                                '-T', str(members)], check=True)

            def one(item):
                key, b = item
                part, cur = parts / f'{key}.jsonl', parts / f'{key}.current'
                t0, attempts, hung, err = time.monotonic(), 0, 0, ''
                while attempts < MAX_ATTEMPTS:
                    attempts += 1
                    db = tmp / f'{key}.try{attempts}.i64'  # fresh copy per attempt: never reuse a modified database
                    shutil.copyfile(tmp / f'{key}.i64', db)
                    job = {'db': str(db), 'variant': a.phase, 'key': key, 'dataset': b['dataset'], 'funcs': b['funcs'],
                           'part': str(part), 'current': str(cur),
                           'keep': str(keep_root / b['dataset'] / f'{key}.json')}
                    jf = tmp / f'{key}.job.json'
                    jf.write_text(json.dumps(job))
                    log = tmp / f'{key}.try{attempts}.log'
                    with open(log, 'w') as lf:
                        proc = subprocess.Popen([sys.executable, __file__, 'worker', str(jf)], env=env, stdout=lf,
                                                stderr=subprocess.STDOUT, text=True)
                        timed_out, started = False, time.monotonic()
                        while proc.poll() is None:  # watchdog: one function may not run longer than --func-timeout
                            time.sleep(5)
                            now = time.time()
                            stuck = cur.exists() and now - cur.stat().st_mtime > a.func_timeout
                            if stuck or (not cur.exists() and time.monotonic() - started > a.open_timeout
                                         and not part.exists()):
                                proc.kill()
                                proc.wait()
                                timed_out = True
                    out_text = log.read_text()[-400:]
                    for f in tmp.glob(f'{key}.try{attempts}.*'):
                        f.unlink(missing_ok=True)
                    if not timed_out and proc.returncode == 0:
                        break
                    if cur.exists():  # the function it was on hung or crashed IDA: record it, continue after it
                        i = int(cur.read_text())
                        ea = dict(map(tuple, b['funcs']))[i]
                        with open(part, 'a') as fh:
                            fh.write(json.dumps({'dataset': b['dataset'], 'variant': a.phase, 'key': key, 'i': i,
                                                 'fva': hex(ea), 'failed': 'timeout' if timed_out else 'crash'}) + '\n')
                        cur.unlink()
                        hung += 1
                        continue
                    err = 'timeout before first function' if timed_out else out_text
                    break
                got = set()
                if part.exists():
                    got = {json.loads(l)['i'] for l in part.read_text().splitlines() if l.strip()}
                missing = [(i, ea) for i, ea in b['funcs'] if i not in got]
                if missing:  # binary-level failure: every remaining function is recorded as failed, not retried silently
                    with open(part, 'a') as fh:
                        for i, ea in missing:
                            fh.write(json.dumps({'dataset': b['dataset'], 'variant': a.phase, 'key': key, 'i': i,
                                                 'fva': hex(ea), 'failed': f'binary: {err or "attempts exhausted"}'}) + '\n')
                (parts / f'{key}.done').write_text('')
                (tmp / f'{key}.i64').unlink(missing_ok=True)
                print(json.dumps({'shard': shard, 'key': key, 'attempts': attempts, 'hung': hung,
                                  'missing': len(missing), 'seconds': round(time.monotonic() - t0, 1)}), flush=True)

            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(one, sorted(todo.items())))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with open(odir / f'{shard}.jsonl.tmp', 'w') as fh:
            for key, b in sorted(binaries.items()):
                recs = {}
                for l in (parts / f'{key}.jsonl').read_text().splitlines():
                    if l.strip():
                        r = json.loads(l)
                        recs.setdefault(r['i'], r)
                for i, _ in b['funcs']:  # plan order, exactly one record per pool row
                    fh.write(json.dumps(recs[i]) + '\n')
        (odir / f'{shard}.jsonl.tmp').replace(final)
        shutil.rmtree(parts)
        print(json.dumps({'shard_done': shard, 'binaries': len(binaries)}), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        worker(sys.argv[2])
        sys.exit(0)
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['run'])
    p.add_argument('phase', choices=['original', 'Oc'])
    p.add_argument('plan')
    p.add_argument('idbs')
    p.add_argument('out')
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--tmp', default=os.environ.get('TMPDIR', '/tmp'))
    p.add_argument('--func-timeout', type=float, default=600, help='max seconds Hex-Rays may spend on one function')
    p.add_argument('--open-timeout', type=float, default=3600,
                   help='max seconds from process start to the first function (open + symbol stripping)')
    p.add_argument('--keep-dir', help='keep/ of the CLAP export (else <out>/keep from this run\'s original phase)')
    run(p.parse_args())
