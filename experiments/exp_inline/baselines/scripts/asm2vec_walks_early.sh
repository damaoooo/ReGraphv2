#!/usr/bin/env bash
# Inline ablation: the Asm2vec test-pool walks need only the TRAINING vocabulary (asm_walks_training/vocabulary.csv,
# written before asm_training starts), not the trained model, so they can run while asm_training is still going.
# Same container call as asm2vec_one_pve.sh step "walks"; writes the same exit/log files, so asm2vec_one_pve.sh later
# skips walks and runs only the inference.
# usage: asm2vec_walks_early.sh <original|Oc> <dataset>
V=$1; D=$2
B=/data/rell-baselines-inline; ROOT=$B/code; OUT=$B/$V; IN=/repo/runs/$V; P=$IN/pool_$D; LOG=$OUT/logs/test_$D
mkdir -p $LOG
[ "$(cat $OUT/logs/asm_walks_training.exit)" = 0 ] || { echo "no training vocabulary"; exit 1; }
[ "$(cat $LOG/asm_walks.exit 2>/dev/null)" = 0 ] && exit 0
nice docker run --rm --name rell-inline-$V-$D-asm_walks -u $(id -u):$(id -g) -e HOME=/tmp --cpus=16 --memory=40g --network=none \
  -e CUDA_VISIBLE_DEVICES=-1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 \
  -v $ROOT:/repo:ro -v $OUT:$IN rell-asm2vec:cpu python /repo/Models/Asm2vec/i2v_preprocessing_serial.py -i $P/disasm -o $P/asm_walks \
  --workers 15 -v $IN/asm_walks_training/vocabulary.csv >> $LOG/asm_walks.log 2>&1
rc=$?; echo $rc > $LOG/asm_walks.exit; echo "$(date -Is) $D asm_walks exit $rc (early)" >> $LOG/driver.log
