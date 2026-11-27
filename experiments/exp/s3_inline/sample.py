"""candidate lists, protocol cpu_seed42 (EXPERIMENT_PLAN.md §2, §3.1).

Reuses shared_candidates/sample_candidates.py (read-only, unchanged: query/negative streams, 8192-query blocks,
oversample 64, with-replacement negatives excluding the anchor's whole group, MANIFEST, .partial -> atomic publish)
and test_candidates.py, exactly like sample_coreutils.py did; only these differ:
  pool    the frozen test pool of the dataset: keys.parquet row = 0..N-1, every row is in the pool
  groups  Dataset-1 (project, library, function_name); coreutils (program, function_name)
  tasks   XA  ISA family differs; bits, compiler, version, opt equal
          XO  opt differs; family, bits, compiler, version equal
          XC  compiler differs (gcc <-> clang; versions are not compared); opt, family, bits equal
          XM  any other build of the group
  ids     subset (dataset) Dataset-1 = 1, coreutils = 2; task XA 1, XO 2, XC 3, XM 4; pools 100 and 10,000
usage: sample.py publish <dataset1|coreutils> <lists root>
       sample.py test <lists root>/<dataset1|coreutils>
"""
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SHARED = Path('/artifact/rell/Scripts/scoring')
EXP = Path('/artifact/rell/workspace/exp')
sys.path.insert(0, str(SHARED))
import sample_candidates as sc  # noqa: E402

import os
sc.PROTOCOL = os.environ.get('LIST_PROTOCOL', 'cpu_seed42_inline')  # inline ablation copy (s3_inline)
sc.SUBSET_ID = {'dataset1': 1, 'coreutils': 2}
sc.TASK_ID = {'XA': 1, 'XO': 2, 'XC': 3, 'XM': 4}
sc.__file__ = str(Path(__file__).resolve())  # the manifest records this script's sha256
FAM = {'arm32': ('arm', 32), 'arm64': ('arm', 64), 'mips32': ('mips', 32), 'mips64': ('mips', 64),
       'x86': ('x86', 32), 'x64': ('x86', 64)}


def paths(subset):
    P = Path(os.environ.get('POOL_OUT', EXP / 'pools-inline'))
    return P / subset / 'keys.parquet', P / subset / 'pool_rows.npy'


def load_subset(subset):
    sc.KEYS, sc.TALOS_ROWS = paths(subset)
    d = pd.read_parquet(sc.KEYS)
    assert (d.row.to_numpy() == np.arange(len(d))).all()
    gkey = (d.project + '\0' + d.library + '\0' + d.function_name) if subset == 'dataset1' else (d.program + '\0' + d.function_name)
    ctx = {'subset': subset, 'fam': np.array([FAM[a][0] for a in d.arch]), 'bits': np.array([FAM[a][1] for a in d.arch]),
           'comp': d.compiler.to_numpy(), 'ver': d.version.to_numpy(), 'opt': d.opt.to_numpy(),
           'grp': pd.factorize(gkey)[0].astype(np.int32)}
    ctx['pool'] = np.load(sc.TALOS_ROWS).astype(np.uint32)
    members = defaultdict(list)
    for i in ctx['pool']:
        members[ctx['grp'][i]].append(int(i))
    ctx['members'] = members
    return ctx


def task_ok(ctx, t, i, j):
    f, b, c, v, o = ctx['fam'], ctx['bits'], ctx['comp'], ctx['ver'], ctx['opt']
    return {'XA': lambda: f[i] != f[j] and b[i] == b[j] and c[i] == c[j] and v[i] == v[j] and o[i] == o[j],
            'XO': lambda: o[i] != o[j] and f[i] == f[j] and b[i] == b[j] and c[i] == c[j] and v[i] == v[j],
            'XC': lambda: c[i] != c[j] and o[i] == o[j] and f[i] == f[j] and b[i] == b[j],
            'XM': lambda: True}[t]()


sc.load_subset = load_subset
sc.task_ok = task_ok

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'publish':
        subset, root = sys.argv[2], sys.argv[3]
        sc.KEYS, sc.TALOS_ROWS = paths(subset)
        sys.argv = [sc.__file__, subset, root]
        sc.main()
    elif cmd == 'test':
        target = sys.argv[2]
        sc.KEYS, sc.TALOS_ROWS = paths(Path(target).name)
        sys.argv = [sc.__file__, target]
        runpy.run_path(str(SHARED / 'test_candidates.py'), run_name='__main__')
    else:
        sys.exit(__doc__)
