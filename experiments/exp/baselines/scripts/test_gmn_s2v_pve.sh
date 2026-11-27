#!/usr/bin/env bash
# S5 test side for GMN + s2v-opc only (Asm2vec still training; its inference is asm2vec_test_pve.sh), run on pve:
# coreutils then Dataset-1. Per dataset: pool opcode matrices with this input's training vocabulary, s2v embeddings
# with the author-pair probe, GMN probe (must be 0) and Pool100 scoring with 20 shards x 2 CPUs (+ s2v 8 + running
# Asm2vec training 16 <= 64 cores). Steps are the same container calls as test_pve.sh.
# usage: test_gmn_s2v_pve.sh <original|Oc>
set -uo pipefail
V=$1; SH=20
B=/data/rell-baselines; ROOT=$B/code; OUT=$B/$V; IN=/repo/runs/$V
for s in prepare_neural gmn_train s2v-opc_train; do
  [ "$(cat $OUT/logs/$s.exit 2>/dev/null)" = 0 ] || { echo "training step $s not ok" >> $OUT/logs/test_gmn_s2v.log; exit 1; }
done
for D in coreutils dataset1; do
  P=$IN/pool_$D; LOG=$OUT/logs/test_$D; mkdir -p $LOG
  run() {  # name cpus mem image cmd...
    local name=$1 cpus=$2 mem=$3 image=$4; shift 4
    nice docker run --rm --name rell-$V-$D-$name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=$cpus --memory=$mem --network=none \
      -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
      -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
      -v $ROOT:/repo:ro -v $OUT:$IN -v $B/lists:/lists:ro -v $B/scripts:/scripts:ro "$image" "$@" >> $LOG/$name.log 2>&1
    local rc=$?; echo $rc > $LOG/$name.exit; echo "$(date -Is) $D $name exit $rc" >> $LOG/driver.log; return $rc
  }
  echo "$(date -Is) start gmn+s2v $V $D" >> $LOG/driver.log
  [ -f $OUT/pool_$D/preprocessing_complete.json ] || run preprocess 2 64g rell-gmn:cpu python /scripts/preprocess_pool.py \
      $P $P/keys.csv $V $IN/preprocessing/opcodes_dict.json $P || continue
  ( run s2v 8 32g rell-s2v:cpu python /repo/compiler_subset/s2v_embeddings.py --model $IN/s2v-opc \
        --features $P/digraph_opcode_features_200.json --functions $P/functions_s2v.csv --output $P/s2v_features --probe ) &
  if run gmn_probe 2 16g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
      --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn_probe --probe \
     && grep -q '"passed": true' $OUT/pool_$D/gmn_probe/probe.json; then
    for i in $(seq 0 $((SH - 1))); do
      run gmn_$i 2 12g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
          --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn --shard $i --shards $SH &
    done
    wait
    run gmn_aggregate 1 4g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
        --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn --aggregate
  else
    echo "$(date -Is) $D GMN probe failed; GMN scoring skipped" >> $LOG/driver.log; wait
  fi
  echo "$(date -Is) done gmn+s2v $V $D" >> $LOG/driver.log
done
echo "$(date -Is) all done" >> $OUT/logs/test_gmn_s2v.log
