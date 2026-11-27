#!/usr/bin/env bash
# Inline ablation, GMN cross evaluation on the common subset (Pool100), to separate model and data effects:
#   main_on_inline  main model + main vocabulary, INLINE pool  (lists $B/lists_gmn/common_inline/<D>)
#   inline_on_main  inline model + inline vocabulary, MAIN pool (lists $B/lists_gmn/common_main/<D>)
# The pool is copied into the model's root (pool_x_<D>: disasm + keys.csv) and preprocessed with that model's
# opcode vocabulary (preprocess_pool.py), then scored with gmn.py exactly as in gmn_common_pve.sh.
# usage: gmn_cross_pve.sh <original|Oc> <main_on_inline|inline_on_main> [shards]
set -uo pipefail
V=$1; MODE=$2; SH=${3:-20}
B=/data/rell-baselines-inline; ROOT=$B/code; IN=/repo/runs/$V
if [ $MODE = main_on_inline ]; then OUT=$B/main_$V; SRC=$B/$V; LT=common_inline
else OUT=$B/$V; SRC=$B/main_$V; LT=common_main; fi
LOG=$OUT/logs/gmn_cross; mkdir -p $LOG
run() {  # name cpus mem image cmd...
  local name=$1 cpus=$2 mem=$3 image=$4; shift 4
  nice docker run --rm --name rell-inline-x-$MODE-$V-$name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=$cpus --memory=$mem --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
    -v $ROOT:/repo:ro -v $OUT:$IN -v $B:/b:ro -v $B/scripts:/scripts:ro "$image" "$@" >> $LOG/$name.log 2>&1
  local rc=$?; echo $rc > $LOG/$name.exit; echo "$(date -Is) $name exit $rc" >> $LOG/driver.log; return $rc
}
echo "$(date -Is) start $MODE $V" >> $LOG/driver.log
for D in coreutils dataset1; do
  X=$OUT/pool_x_$D; P=$IN/pool_x_$D
  mkdir -p $X
  [ -d $X/disasm ] || cp -r $SRC/pool_$D/disasm $X/
  cp $SRC/pool_$D/keys.csv $X/keys.csv
  [ -f $X/preprocessing_complete.json ] || run preprocess_$D 2 64g rell-gmn:cpu python /scripts/preprocess_pool.py \
      $P $P/keys.csv $V $IN/preprocessing/opcodes_dict.json $P || continue
  for i in $(seq 0 $((SH - 1))); do
    run ${D}_gmn_$i 2 12g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
        --functions $P/functions_gmn.csv --lists /b/lists_gmn/$LT/$D --output $P/gmn_cross --shard $i --shards $SH &
  done
  wait
  run ${D}_gmn_aggregate 1 4g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
      --functions $P/functions_gmn.csv --lists /b/lists_gmn/$LT/$D --output $P/gmn_cross --aggregate
done
echo "$(date -Is) all done" >> $LOG/driver.log
