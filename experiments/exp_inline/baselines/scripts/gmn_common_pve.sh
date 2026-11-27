#!/usr/bin/env bash
# Inline ablation, GMN on the paired common-function subset (Pool100; GMN is pair-dependent, so it is re-run on the
# common lists, same gmn.py / containers / shards as test_gmn_s2v_pve.sh). Run on pve after test_gmn_s2v_pve.sh.
#   inline  model $B/<V>/gmn, inline pool features (pool_<D> of test_gmn_s2v)      lists $B/lists_gmn/common_inline/<D> (inline rows)
#   main    main model (exp/baselines/models/<V>/gmn), main pool disasm, opcode vocabulary rebuilt with prepare_neural.py
#           from the main training features ($B/main_<V>, same layout as <V>)      lists $B/lists_gmn/common_main/<D>   (main rows)
#           CHECK first: coreutils on the main cpu_seed42 lists ($B/lists_main/coreutils) must reproduce the published GMN.
# usage: gmn_common_pve.sh <original|Oc> <inline|main> [shards]
set -uo pipefail
V=$1; MODE=$2; SH=${3:-20}
B=/data/rell-baselines-inline; ROOT=$B/code; IN=/repo/runs/$V
OUT=$B/$V; [ $MODE = main ] && OUT=$B/main_$V
LOG=$OUT/logs/gmn_common; mkdir -p $LOG
run() {  # name cpus mem image cmd...
  local name=$1 cpus=$2 mem=$3 image=$4; shift 4
  nice docker run --rm --name rell-inline-$MODE-$V-$name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=$cpus --memory=$mem --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
    -v $ROOT:/repo:ro -v $OUT:$IN -v $B:/b:ro -v $B/scripts:/scripts:ro "$image" "$@" >> $LOG/$name.log 2>&1
  local rc=$?; echo $rc > $LOG/$name.exit; echo "$(date -Is) $name exit $rc" >> $LOG/driver.log; return $rc
}
gmn_lists() {  # tag D lists_dir
  local tag=$1 D=$2 L=$3 P=$IN/pool_$2
  for i in $(seq 0 $((SH - 1))); do
    run ${tag}_${D}_gmn_$i 2 12g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
        --functions $P/functions_gmn.csv --lists $L --output $P/gmn_$tag --shard $i --shards $SH &
  done
  wait
  run ${tag}_${D}_gmn_aggregate 1 4g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
      --functions $P/functions_gmn.csv --lists $L --output $P/gmn_$tag --aggregate
}
echo "$(date -Is) start $MODE $V" >> $LOG/driver.log
if [ $MODE = main ]; then
  [ -f $OUT/preprocessing/opcodes_dict.json ] || run prepare_neural 2 64g rell-gmn:cpu python /repo/rell/prepare_neural.py \
      --features $IN/features --output $IN/preprocessing --splits training validation || exit 1
  for D in coreutils dataset1; do
    P=$IN/pool_$D
    [ -f $OUT/pool_$D/preprocessing_complete.json ] || run preprocess_$D 2 64g rell-gmn:cpu python /scripts/preprocess_pool.py \
        $P $P/keys.csv $V $IN/preprocessing/opcodes_dict.json $P || exit 1
  done
  gmn_lists check coreutils /b/lists_main/coreutils
fi
for D in coreutils dataset1; do
  L=/b/lists_gmn/common_inline/$D; [ $MODE = main ] && L=/b/lists_gmn/common_main/$D
  gmn_lists common $D $L
done
echo "$(date -Is) all done" >> $LOG/driver.log
