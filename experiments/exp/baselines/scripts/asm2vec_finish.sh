#!/usr/bin/env bash
# S5: for one input x dataset, wait for the pve Asm2vec inference (asm_infer.exit = 0), pull embeddings.csv, index
# it (prepare_asm2vec.py: every pool row must have a vector, L2-normalized) and score Pool100 + Pool10000 with
# score.py vector into scores/cpu_seed42/<dataset>/asm2vec_<input>/. Local, nice, 2 threads.
# usage: asm2vec_finish.sh <original|Oc> <dataset>
V=$1; D=$2; H=pve1; [ "$V" = Oc ] && H=pve2
B=/artifact/rell/workspace/exp/baselines
R=/data/rell-baselines/$V
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=
L=$B/logs/asm2vec_finish_${V}_$D.log
until [ "$(ssh -o BatchMode=yes $H "cat $R/logs/test_$D/asm_infer.exit 2>/dev/null")" = 0 ]; do sleep 300; done
mkdir -p $B/pool/$D/$V/asm2vec_inference
rsync -a $H:$R/pool_$D/asm2vec_inference/ $B/pool/$D/$V/asm2vec_inference/ >> $L 2>&1
nice $PY $B/scripts/prepare_asm2vec.py $B/pool/$D/$V/asm2vec_inference/embeddings.csv $B/pool/$D/keys.csv $V \
  $B/pool/$D/$V/asm2vec_features >> $L 2>&1 || { echo FAIL-prepare >> $L; exit 1; }
for pool in 100 10000; do
  nice $PY $B/scripts/score.py $D vector $B/pool/$D/$V/asm2vec_features \
    /artifact/rell/workspace/exp/scores/cpu_seed42/$D/asm2vec_$V $pool 2 >> $L 2>&1 || echo FAIL-p$pool >> $L
done
echo done >> $L
