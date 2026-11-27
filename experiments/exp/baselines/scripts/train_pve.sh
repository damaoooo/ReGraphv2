#!/usr/bin/env bash
# S5 training on a pve host (run there). Author configs unchanged: GMN 16 epochs, s2v-opc 5 epochs (rell/model_run.py,
# seed in the author code), Asm2vec 10 epochs; opcode vocabulary from this input's own train+validation split
# (rell/prepare_neural.py). Inputs/outputs live on the HDD under /data/rell-baselines/<variant>; images and code stay
# as copied. CPU budget per host <= 64 cores: prepare 2, then GMN 16 + s2v 16 + Asm2vec 16 concurrently.
# usage: train_pve.sh <original|Oc>
set -uo pipefail
V=$1
B=/data/rell-baselines
ROOT=$B/code
OUT=$B/$V
IN=/repo/runs/$V
LOG=$OUT/logs; mkdir -p $LOG
run() {  # name cpus mem image cmd...
  local name=$1 cpus=$2 mem=$3 image=$4; shift 4
  nice docker run --rm --name rell-$V-$name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=$cpus --memory=$mem --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
    -v $ROOT:/repo:ro -v $OUT:$IN "$image" "$@" >> $LOG/$name.log 2>&1
  local rc=$?; echo $rc > $LOG/$name.exit; echo "$(date -Is) $name exit $rc" >> $LOG/driver.log; return $rc
}
FP=$(cat $OUT/features/training/complete.json $OUT/features/validation/complete.json | sha256sum | cut -c1-64)
cat > $OUT/gate.json <<EOF
{"formal_ready": true, "provenance_policy": "S5 (EXPERIMENT_PLAN.md v1.5)",
 "input_fingerprint": "$FP",
 "inputs": "S2 IDA features (Cluster, Lumina off) filtered to talos/$V/protocol training/validation selections (>=5 BB, hashopcodes dedup, seed 11)"}
EOF
echo "$(date -Is) start $V fp=$FP" >> $LOG/driver.log
( run asm_walks_training 16 40g rell-asm2vec:cpu python /repo/Models/Asm2vec/i2v_preprocessing_serial.py \
      -i $IN/features/training/acfg_disasm_Dataset-1_training -o $IN/asm_walks_training --workers 15 &&
  run asm_training 16 40g rell-asm2vec:cpu python /repo/Models/Asm2vec/i2v.py --asm2vec --train -e 10 -w 16 \
      --inputdir $IN/asm_walks_training -o $IN/asm2vec ) &
run prepare_neural 2 64g rell-gmn:cpu python /repo/rell/prepare_neural.py --features $IN/features \
    --output $IN/preprocessing --splits training validation || { wait; exit 1; }
for m in gmn s2v-opc; do
  img=rell-gmn:cpu; [ $m = s2v-opc ] && img=rell-s2v:cpu
  mkdir -p $OUT/$m
  ( run ${m}_train 16 32g $img python /repo/rell/model_run.py --model $m --mode train --dataset-root $IN/protocol \
      --features-root $IN/preprocessing --output $IN/$m --input-fingerprint $FP --gate-report $IN/gate.json ) &
done
wait
echo "$(date -Is) all done $V" >> $LOG/driver.log
