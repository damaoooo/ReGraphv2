"""RQ1 (pipeline reliability) from the 2026-10-31 Cluster run: per-stage success at binary and function level.

Input: ~/lift-cost-stats/lift_stats.parquet (one row per build; Dataset-1 5,489, coreutils 6,848; read-only).
Binary level: a build counts as lifted / re-optimized / recompiled when the step produced its output (lift_status ok,
reopt_Oc_ok, recompile_re_ok). Function level (IDA functions): Hex-Rays decompiled (= not skipped), lifted
(lift_defined), lifted exactly (defined - approx), rejected by the lifter (lift_failed).
Output: ~/Downloads/rell/workspace/docs/docs/report/rq1_stats.json and a printed summary.
"""
import json
from pathlib import Path

import pandas as pd

d = pd.read_parquet('/home/user/lift-cost-stats/lift_stats.parquet')
out = {}
for ds, g in d.groupby('dataset'):
    n = len(g)
    ok = g[g.lift_status == 'ok']
    b = {'binaries': n, 'lifted': int((g.lift_status == 'ok').sum()),
         'reopt_Oc': int((g.reopt_Oc_ok == True).sum()), 'recompiled_re': int((g.recompile_re_ok == True).sum()),  # noqa: E712
         'archs': sorted(g.arch.unique().tolist())}
    f_ida = int(ok.ida_functions.sum())
    f = {'ida_functions': f_ida, 'decompiled': int(f_ida - ok.lift_skipped.sum()), 'lifted': int(ok.lift_defined.sum()),
         'lifted_exact': int((ok.lift_defined - ok.lift_approx).sum()), 'rejected': int(ok.lift_failed.sum()),
         'skipped_by_hexrays': int(ok.lift_skipped.sum())}
    per_arch = {a: {'ida_functions': int(x.ida_functions.sum()), 'lifted': int(x.lift_defined.sum()),
                    'rejected': int(x.lift_failed.sum()), 'skipped': int(x.lift_skipped.sum())}
                for a, x in ok.groupby('arch')}
    out[ds] = {'binary': b, 'function': f, 'per_arch': per_arch}
    print(f"{ds}: binaries {n}, lifted {b['lifted']} ({b['lifted']/n:.2%}), Oc {b['reopt_Oc']}, .re {b['recompiled_re']}; "
          f"functions {f_ida:,}: decompiled {f['decompiled']/f_ida:.2%}, lifted {f['lifted']/f_ida:.2%} "
          f"(of decompiled {f['lifted']/f['decompiled']:.2%}), exact {f['lifted_exact']/f_ida:.2%}, rejected {f['rejected']/f_ida:.2%}")
    print('   missing:', g[g.lift_status != 'ok'].binary_name.tolist())
Path('/artifact/rell/workspace/docs/docs/report/rq1_stats.json').write_text(json.dumps(out, indent=1))
