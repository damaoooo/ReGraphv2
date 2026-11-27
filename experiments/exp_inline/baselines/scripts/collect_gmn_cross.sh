#!/usr/bin/env bash
# Pull the GMN cross evaluation (gmn_cross_pve.sh) of both inputs and print the 2x2 table (model x pool) per input.
set -uo pipefail
W=/artifact/rell/workspace; C=$W/exp/scores/cpu_seed42_inline_common/cross; R=/data/rell-baselines-inline
for V in original Oc; do
  H=pve1; [ $V = Oc ] && H=pve2
  until ssh -o BatchMode=yes $H "grep -q 'all done' $R/$V/logs/gmn_cross/driver.log 2>/dev/null"; do sleep 120; done
  for D in coreutils dataset1; do
    mkdir -p $C/$D/gmn_main_on_inline_$V $C/$D/gmn_inline_on_main_$V
    rsync -a --include='X?_p100/***' --exclude='*' $H:$R/main_$V/pool_x_$D/gmn_cross/ $C/$D/gmn_main_on_inline_$V/
    rsync -a --include='X?_p100/***' --exclude='*' $H:$R/$V/pool_x_$D/gmn_cross/ $C/$D/gmn_inline_on_main_$V/
  done
done
/artifact/rell/.venv/bin/python - <<'PY'
import numpy as np
from pathlib import Path
S = Path('/artifact/rell/workspace/exp/scores/cpu_seed42_inline_common')
def r1(p):
    f = p / 'ranks.npy'
    return f'{(np.load(f) == 1).mean() * 100:.1f}' if f.exists() else '—'
for ds in ('coreutils', 'dataset1'):
    print(f'\n### {ds} GMN Pool100 R@1, common subset')
    print('| input | model | pool | XA | XO | XC | XM |\n|---|---|---|---:|---:|---:|---:|')
    for V in ('original', 'Oc'):
        for model, pool, d in (('main', 'noinline', S / 'noinline' / ds / f'gmn_{V}'),
                               ('main', 'inline', S / 'cross' / ds / f'gmn_main_on_inline_{V}'),
                               ('inline', 'noinline', S / 'cross' / ds / f'gmn_inline_on_main_{V}'),
                               ('inline', 'inline', S / 'inline' / ds / f'gmn_{V}')):
            print(f'| {V} | {model} | {pool} | ' + ' | '.join(r1(d / f'{t}_p100') for t in ('XA', 'XO', 'XC', 'XM')) + ' |')
PY
echo "cross done $(date -Is)"
