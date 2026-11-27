#!/usr/bin/env bash
# Inline ablation, local side for GMN + s2v of one input: wait for the pve chain (test_gmn_s2v -> gmn_common inline ->
# gmn_common main), then
#   pull_and_score.sh <V>  (full inline pool: GMN Pool100 results, s2v embeddings + score.py vector)
#   GMN common: inline -> scores/cpu_seed42_inline_common/inline/<D>/gmn_<V>, main -> .../noinline/<D>/gmn_<V>
#   main check: coreutils on the main lists vs the published exp/scores/cpu_seed42/coreutils/gmn_<V> (ranks must be equal)
# usage: collect_gmn_s2v.sh <original|Oc>
set -uo pipefail
V=$1; H=pve1; [ "$V" = Oc ] && H=pve2
W=/artifact/rell/workspace; B=$W/exp_inline/baselines; C=$W/exp/scores/cpu_seed42_inline_common
R=/data/rell-baselines-inline
until ssh -o BatchMode=yes $H "grep -q 'all done' $R/main_$V/logs/gmn_common/driver.log 2>/dev/null"; do sleep 120; done
bash $B/scripts/pull_and_score.sh $V
for D in coreutils dataset1; do
  mkdir -p $C/inline/$D/gmn_$V $C/noinline/$D/gmn_$V
  rsync -a --include='X?_p100/***' --exclude='*' $H:$R/$V/pool_$D/gmn_common/ $C/inline/$D/gmn_$V/
  rsync -a --include='X?_p100/***' --exclude='*' $H:$R/main_$V/pool_$D/gmn_common/ $C/noinline/$D/gmn_$V/
done
mkdir -p $B/check_main_gmn/$V
rsync -a --include='X?_p100/***' --exclude='*' $H:$R/main_$V/pool_coreutils/gmn_check/ $B/check_main_gmn/$V/
/artifact/rell/.venv/bin/python - $B/check_main_gmn/$V $W/exp/scores/cpu_seed42/coreutils/gmn_$V <<'PY'
import sys, numpy as np
a, b = sys.argv[1], sys.argv[2]
for t in ('XA', 'XO', 'XC', 'XM'):
    x, y = np.load(f'{a}/{t}_p100/ranks.npy'), np.load(f'{b}/{t}_p100/ranks.npy')
    print('main GMN check', t, 'equal' if np.array_equal(x, y) else f'DIFF {(x != y).mean():.4f}',
          'R@1', round((x == 1).mean() * 100, 2), 'published', round((y == 1).mean() * 100, 2))
PY
echo "collect $V done $(date -Is)"
