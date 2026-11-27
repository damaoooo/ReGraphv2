"""Local stand-in for the Cluster ida-batch driver: run Scripts/cluster/{make_i64,lift_one}.py per input.

Each input runs in its own temp cwd (as driver.py does) with env from the ida_stage.sbatch:
IDADIR, PYTHONPATH=$IDADIR/idalib/python, IDAUSR (license + Lumina off, no plugins), 1 BLAS thread.
usage: run_ida_stage.py {i64|lift} IN_ROOT OUT_ROOT -j N [--timeout S] INPUT...
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

CODE = "/artifact/rell/workspace/exp/vuln/code/rell_armattr"
IDADIR = "/home/user/ida-pro-9.4"
IDAUSR = "/artifact/rell/workspace/exp/vuln/idausr"
PY = "/home/user/miniconda3/envs/ReLL/bin/python"

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["i64", "lift"])
ap.add_argument("in_root")
ap.add_argument("out_root")
ap.add_argument("-j", type=int, default=6)
ap.add_argument("--timeout", type=int, default=43200)
ap.add_argument("inputs", nargs="+")
a = ap.parse_args()

script = os.path.join(CODE, "Scripts/cluster", {"i64": "make_i64.py", "lift": "lift_one.py"}[a.stage])
env = dict(os.environ, IDADIR=IDADIR, PYTHONPATH=os.path.join(IDADIR, "idalib/python"), IDAUSR=IDAUSR,
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
if a.stage == "i64":
    env.update(I64_IN_ROOT=os.path.abspath(a.in_root), I64_OUT_ROOT=os.path.abspath(a.out_root))
else:
    env.update(LIFT_IN_ROOT=os.path.abspath(a.in_root), LIFT_OUT_ROOT=os.path.abspath(a.out_root))
status_dir = os.path.join(a.out_root, f"_{a.stage}_status")
os.makedirs(status_dir, exist_ok=True)


def one(src):
    src = os.path.abspath(src)
    work = tempfile.mkdtemp(prefix=f"vuln_{a.stage}_", dir=os.environ.get("TMPDIR", "/tmp"))
    t0 = time.time()
    try:
        p = subprocess.run([PY, script, src], cwd=work, env=dict(env, TMPDIR=work),
                           capture_output=True, text=True, timeout=a.timeout)
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        rec = json.loads(lines[-1]) if lines else {"input": src, "ok": False, "error": f"exit {p.returncode}, no JSON"}
        rec["rc"] = p.returncode
        with open(os.path.join(status_dir, os.path.basename(src) + ".stderr"), "w") as f:
            f.write(p.stderr[-50000:])
    except subprocess.TimeoutExpired:
        rec = {"input": src, "ok": False, "error": "TIMEOUT"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rec["wall"] = round(time.time() - t0, 1)
    with open(os.path.join(status_dir, "status.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


with ThreadPoolExecutor(a.j) as ex:
    for rec in ex.map(one, a.inputs):
        print(json.dumps(rec), flush=True)
