"""S11 EIR ablation lists, protocol cpu_seed42_eir: identical to cpu_seed42 (s3/sample.py: same tasks, seed 42,
subset ids Dataset-1 1 / coreutils 2, task ids XA 1 XO 2 XC 3 XM 4, pools 100 and 10,000, same keys.parquet row space);
only the pool changes to pools/<ds>/pool_rows_eir.npy (pool_eir.py). Used ONLY for the ablation table.
usage: sample_eir.py publish <dataset1|coreutils> <lists root>
       sample_eir.py test <lists root>/<dataset1|coreutils>
"""
import runpy, sys
from pathlib import Path

sys.path.insert(0, '/artifact/rell/workspace/exp/s3')
import sample as r2  # noqa: E402

sc = r2.sc
sc.PROTOCOL = 'cpu_seed42_r2_eir'  # id recorded in the frozen lists (dir now lists/cpu_seed42_eir)
sc.__file__ = str(Path(__file__).resolve())


def paths(subset):
    return r2.EXP / 'pools' / subset / 'keys.parquet', r2.EXP / 'pools' / subset / 'pool_rows_eir.npy'


r2.paths = paths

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
        runpy.run_path(str(r2.SHARED / 'test_candidates.py'), run_name='__main__')
    else:
        sys.exit(__doc__)
