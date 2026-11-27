#!/usr/bin/env bash
# S5: Asm2vec test side on pve, after asm_training exits 0 (waits for it): walks of each test pool with the training
# vocabulary, then inference with the trained model (same calls as test_pve.sh step 4). coreutils then Dataset-1.
# usage: asm2vec_test_pve.sh <original|Oc>
V=$1
B=/data/rell-baselines; ROOT=$B/code; OUT=$B/$V; IN=/repo/runs/$V
until [ -f $OUT/logs/asm_training.exit ]; do sleep 120; done
[ "$(cat $OUT/logs/asm_training.exit)" = 0 ] || { echo "asm_training failed" >> $OUT/logs/asm2vec_test.log; exit 1; }
for D in coreutils dataset1; do
  P=$IN/pool_$D; LOG=$OUT/logs/test_$D; mkdir -p $LOG
  for step in walks infer; do
    if [ $step = walks ]; then cmd=(python /repo/Models/Asm2vec/i2v_preprocessing_serial.py -i $P/disasm -o $P/asm_walks --workers 15 -v $IN/asm_walks_training/vocabulary.csv)
    else cmd=(python /repo/Models/Asm2vec/i2v.py --asm2vec --inference -e 10 -w 16 --inputdir $P/asm_walks -o $P/asm2vec_inference -c $IN/asm2vec); fi
    nice docker run --rm --name rell-$V-$D-asm_$step -u $(id -u):$(id -g) -e HOME=/tmp --cpus=16 --memory=40g --network=none \
      -e CUDA_VISIBLE_DEVICES=-1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 \
      -v $ROOT:/repo:ro -v $OUT:$IN rell-asm2vec:cpu "${cmd[@]}" >> $LOG/asm_$step.log 2>&1
    rc=$?; echo $rc > $LOG/asm_$step.exit; echo "$(date -Is) $D asm_$step exit $rc" >> $LOG/driver.log
    [ $rc = 0 ] || break
  done
done
echo "$(date -Is) all done" >> $OUT/logs/asm2vec_test.log
