#!/usr/bin/env bash
# Catalog1 / FSS on the common-subset lists, both versions (noinline = main features, inline = exp_inline features)
set -uo pipefail
W=/artifact/rell/workspace; E=$W/exp
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
job() {  # ver root lists keys V m pool
  local ver=$1 root=$2 lists=$3 keys=$4 V=$5 m=$6 pool=$7
  nice $PY $E/s3_inline/score_sig_on_lists.py $root/baselines/scripts/score.py $lists $keys coreutils $m \
    $root/baselines/pool/coreutils/$V/${m}_features $E/scores/cpu_seed42_inline_common/$ver/coreutils/${m}_$V $pool 2 \
    > $E/s3_inline/logs/common_${ver}_${m}_${V}_p$pool.log 2>&1 && echo "ok $ver $m $V p$pool" || echo "FAIL $ver $m $V p$pool"
}
mkdir -p $E/s3_inline/logs
for pool in 100 10000; do for V in original Oc; do for m in fss catalog1; do
  job noinline $E $E/lists/cpu_seed42_inline_common_on_main/coreutils $E/pools/coreutils/keys.parquet $V $m $pool &
  job inline $W/exp_inline $E/lists/cpu_seed42_inline_common_on_inline/coreutils $E/pools-inline/coreutils/keys.parquet $V $m $pool &
done; done; wait; done
echo "ALL DONE $(date -Is)"
