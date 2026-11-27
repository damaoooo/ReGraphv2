#!/usr/bin/env bash
# S12 GMN / s2v-opc inputs and s2v embeddings for one arm (S5 containers and scripts, models, recovered vocab).
# usage: run_gmn_s2v.sh <original|Oc>
set -euo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
B=/artifact/rell/workspace/exp/baselines
F=$V/feat/$A
run() {  # name cpus image cmd...
  local name=$1 cpus=$2 image=$3; shift 3
  nice docker run --rm --name vuln-$A-$name -e HOME=/tmp --cpus=$cpus --memory=24g --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
    -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=$cpus -e TF_NUM_INTEROP_THREADS=1 \
    -v $B/code/binary_function_similarity_rell:/repo:ro -v $B/scripts:/scripts:ro -v $V:/vuln -v $B/models/$A:/repo/runs/$A:ro \
    "$image" "$@" > $V/logs/${A}_$name.log 2>&1
}
[ -f $F/preprocessing_complete.json ] || run preprocess 2 rell-gmn:cpu python /scripts/preprocess_pool.py \
  /vuln/feat/$A /vuln/feat/$A/keys.csv $A /vuln/vocab/$A/opcodes_dict.json /vuln/feat/$A
[ -f $F/s2v_features/complete.json ] || run s2v 4 rell-s2v:cpu python /repo/compiler_subset/s2v_embeddings.py --model /repo/runs/$A/s2v-opc \
  --features /vuln/feat/$A/digraph_opcode_features_200.json --functions /vuln/feat/$A/functions_s2v.csv \
  --output /vuln/feat/$A/s2v_features --probe
echo "$A gmn/s2v inputs done"
