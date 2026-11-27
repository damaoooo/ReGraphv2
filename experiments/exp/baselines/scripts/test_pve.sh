#!/usr/bin/env bash
# S5 test side on a pve host (run there, after train_pve.sh finished), for one input and one dataset:
#   1 opcode matrices of the pool with this input's training vocabulary (preprocess_pool.py, rell-gmn:cpu)
#   2 s2v-opc embeddings with --probe (author pair_similarity vs cached embeddings, atol 5e-6) (rell-s2v:cpu)
#   3 GMN probe (author build_testing_generator vs list scorer, must be 0) and Pool100 scoring, SHARDS x 2 CPUs
#   4 Asm2vec walks with the training vocabulary + inference with the trained model (rell-asm2vec:cpu)
# Inputs under /data/rell-baselines: <variant>/pool_<dataset>/{disasm/,keys.csv}, lists/<dataset>/. CPU <= 64 cores.
# usage: test_pve.sh <original|Oc> <dataset1|coreutils> [gmn_shards]
set -uo pipefail
V=$1; D=$2; SH=${3:-20}
B=/data/rell-baselines; ROOT=$B/code; OUT=$B/$V; IN=/repo/runs/$V; P=$IN/pool_$D
LOG=$OUT/logs/test_$D; mkdir -p $LOG
run() {  # name cpus mem image cmd...
  local name=$1 cpus=$2 mem=$3 image=$4; shift 4
  nice docker run --rm --name rell-$V-$D-$name -u $(id -u):$(id -g) -e HOME=/tmp --cpus=$cpus --memory=$mem --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
    -v $ROOT:/repo:ro -v $OUT:$IN -v $B/lists:/lists:ro -v $B/scripts:/scripts:ro "$image" "$@" >> $LOG/$name.log 2>&1
  local rc=$?; echo $rc > $LOG/$name.exit; echo "$(date -Is) $D $name exit $rc" >> $LOG/driver.log; return $rc
}
echo "$(date -Is) start $V $D" >> $LOG/driver.log
[ -f $OUT/pool_$D/preprocessing_complete.json ] || run preprocess 2 64g rell-gmn:cpu python /scripts/preprocess_pool.py \
    $P $P/keys.csv $V $IN/preprocessing/opcodes_dict.json $P || exit 1
( run asm_walks 8 40g rell-asm2vec:cpu python /repo/Models/Asm2vec/i2v_preprocessing_serial.py -i $P/disasm \
      -o $P/asm_walks --workers 7 -v $IN/asm_walks_training/vocabulary.csv &&
  run asm_infer 8 40g rell-asm2vec:cpu python /repo/Models/Asm2vec/i2v.py --asm2vec --inference -e 10 -w 8 \
      --inputdir $P/asm_walks -o $P/asm2vec_inference -c $IN/asm2vec ) &
( run s2v 8 32g rell-s2v:cpu python /repo/compiler_subset/s2v_embeddings.py --model $IN/s2v-opc \
      --features $P/digraph_opcode_features_200.json --functions $P/functions_s2v.csv --output $P/s2v_features --probe ) &
run gmn_probe 2 16g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
    --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn_probe --probe || { wait; exit 1; }
for i in $(seq 0 $((SH - 1))); do
  run gmn_$i 2 12g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
      --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn --shard $i --shards $SH &
done
wait
run gmn_aggregate 1 4g rell-gmn:cpu python /scripts/gmn.py --model $IN/gmn --features $P/graph_func_dict_opc_200.json \
    --functions $P/functions_gmn.csv --lists /lists/$D --output $P/gmn --aggregate
echo "$(date -Is) all done $V $D" >> $LOG/driver.log
