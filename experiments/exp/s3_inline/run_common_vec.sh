#!/usr/bin/env bash
# s2v / Asm2vec (score.py "vector") on the common-subset lists, one side, both datasets and inputs, Pool100 + Pool10000.
#   noinline: main embeddings exp/baselines/pool/<ds>/<V>/<feat>   inline: exp_inline/baselines/pool/<ds>/<V>/<feat>
# usage: run_common_vec.sh <noinline|inline> <s2v|asm2vec>
set -uo pipefail
W=/artifact/rell/workspace; E=$W/exp
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
ver=$1 m=$2; feat=${m}_features
if [ $ver = noinline ]; then root=$E; L=cpu_seed42_inline_common_on_main; K=pools; else root=$W/exp_inline; L=cpu_seed42_inline_common_on_inline; K=pools-inline; fi
mkdir -p $E/s3_inline/logs
for DS in coreutils dataset1; do for V in original Oc; do for pool in 100 10000; do
  f=$root/baselines/pool/$DS/$V/$feat
  [ -f $f/embeddings.npy ] || { echo "missing $f"; continue; }
  nice $PY $E/s3_inline/score_sig_on_lists.py $root/baselines/scripts/score.py $E/lists/$L/$DS $E/$K/$DS/keys.parquet $DS vector \
    $f $E/scores/cpu_seed42_inline_common/$ver/$DS/${m}_$V $pool 2 \
    > $E/s3_inline/logs/common_${DS}_${ver}_${m}_${V}_p$pool.log 2>&1 && echo "ok $ver $DS $m $V p$pool" || echo "FAIL $ver $DS $m $V p$pool" &
done; done; done; wait
echo "ALL DONE $(date -Is)"
