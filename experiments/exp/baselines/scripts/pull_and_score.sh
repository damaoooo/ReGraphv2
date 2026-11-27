#!/usr/bin/env bash
# S5 step 3 for one input: pull GMN Pool100 results (+ probe) and s2v embeddings (+ probe) from its pve host, then
# score s2v with score.py (vector, Pool100 and Pool10000; local, nice, 2 threads). original -> pve1, Oc -> pve2.
# usage: pull_and_score.sh <original|Oc>
set -uo pipefail
V=$1; H=pve1; [ "$V" = Oc ] && H=pve2
B=/artifact/rell/workspace/exp/baselines
S=/artifact/rell/workspace/exp/scores/cpu_seed42
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
for D in coreutils dataset1; do
  R=/data/rell-baselines/$V/pool_$D
  mkdir -p $S/$D/gmn_$V $B/pool/$D/$V/s2v_features
  rsync -a --include='X?_p100/***' --include='blocks/***' --exclude='*' $H:$R/gmn/ $S/$D/gmn_$V/
  rsync -a $H:$R/gmn_probe/probe.json $S/$D/gmn_$V/probe.json
  rsync -a $H:$R/preprocessing_complete.json $B/pool/$D/$V/preprocessing_complete.json
  rsync -a $H:$R/s2v_features/ $B/pool/$D/$V/s2v_features/
  for pool in 100 10000; do
    nice $PY $B/scripts/score.py $D vector $B/pool/$D/$V/s2v_features $S/$D/s2v_$V $pool 2 > $B/logs/score_s2v_${D}_${V}_p$pool.log 2>&1 \
      || echo "FAIL s2v $D $V p$pool"
  done
done
echo done > $B/logs/pull_and_score_$V.exit
