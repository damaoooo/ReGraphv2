#!/usr/bin/env bash
# Inline ablation: copy what gmn_common_pve.sh <V> main needs to /data/rell-baselines-inline on the input's pve host
# (original -> pve1, Oc -> pve2): main training features (vocabulary rebuild), main GMN model, main pool disasm + keys,
# the main coreutils lists (Pool100, for the reproduction check), the GMN staging lists, the scripts.
set -euo pipefail
V=$1; H=pve1; [ "$V" = Oc ] && H=pve2
W=/artifact/rell/workspace; MB=$W/exp/baselines; R=/data/rell-baselines-inline
ssh -o BatchMode=yes $H "mkdir -p $R/main_$V/pool_coreutils $R/main_$V/pool_dataset1 $R/lists_main $R/lists_gmn"
rsync -a $MB/code/binary_function_similarity_rell/runs/$V/features $H:$R/main_$V/
rsync -a $MB/models/$V/gmn $H:$R/main_$V/
for D in coreutils dataset1; do
  rsync -a $MB/pool/$D/$V/disasm $H:$R/main_$V/pool_$D/
  rsync -a $MB/pool/$D/keys.csv $H:$R/main_$V/pool_$D/
done
rsync -a --exclude='neg_p10000_*' --exclude=tests $W/exp/lists/cpu_seed42/coreutils $H:$R/lists_main/
rsync -a $W/exp_inline/baselines/lists_gmn/ $H:$R/lists_gmn/
rsync -a $W/exp_inline/baselines/scripts/ $H:$R/scripts/
echo "pushed $V to $H $(date -Is)"
