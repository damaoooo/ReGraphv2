#!/usr/bin/env bash
# S5: Asm2vec test side for ONE dataset on pve (same container calls as asm2vec_test_pve.sh), so the two datasets
# can run in parallel (16 + 16 cores). Waits for asm_training.exit = 0. Skips a step whose exit file is already 0;
# if a step's container is already running (started by asm2vec_test_pve.sh), waits for it instead of restarting.
# usage: asm2vec_one_pve.sh <original|Oc> <dataset>
V=$1; D=$2
B=/data/rell-baselines; ROOT=$B/code; OUT=$B/$V; IN=/repo/runs/$V; P=$IN/pool_$D; LOG=$OUT/logs/test_$D
mkdir -p $LOG
until [ -f $OUT/logs/asm_training.exit ]; do sleep 120; done
[ "$(cat $OUT/logs/asm_training.exit)" = 0 ] || exit 1
for step in walks infer; do
  [ "$(cat $LOG/asm_$step.exit 2>/dev/null)" = 0 ] && continue
  name=rell-$V-$D-asm_$step
  if docker ps --format '{{.Names}}' | grep -qx $name; then
    rc=$(docker wait $name)
  else
    if [ $step = walks ]; then cmd=(python /repo/Models/Asm2vec/i2v_preprocessing_serial.py -i $P/disasm -o $P/asm_walks --workers 15 -v $IN/asm_walks_training/vocabulary.csv)
    else cmd=(python /repo/Models/Asm2vec/i2v.py --asm2vec --inference -e 10 -w 16 --inputdir $P/asm_walks -o $P/asm2vec_inference -c $IN/asm2vec); fi
    nice docker run --rm --name $name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=16 --memory=40g --network=none \
      -e CUDA_VISIBLE_DEVICES=-1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 \
      -v $ROOT:/repo:ro -v $OUT:$IN rell-asm2vec:cpu "${cmd[@]}" >> $LOG/asm_$step.log 2>&1
    rc=$?
  fi
  echo $rc > $LOG/asm_$step.exit; echo "$(date -Is) $D asm_$step exit $rc" >> $LOG/driver.log
  [ "$rc" = 0 ] || exit 1
done
echo "$(date -Is) asm2vec done $V $D" >> $OUT/logs/asm2vec_test.log
