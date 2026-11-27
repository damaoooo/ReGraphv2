#!/usr/bin/env bash
# S12 GMN similarities for one arm (rell-gmn:cpu, model of that arm).  usage: run_gmn.sh <original|Oc>
set -euo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
B=/artifact/rell/workspace/exp/baselines
nice docker run --rm --name vuln-$A-gmn -e HOME=/tmp --cpus=4 --memory=24g --network=none \
  -e CUDA_VISIBLE_DEVICES=-1 -e NVIDIA_VISIBLE_DEVICES=void -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e PYTHONHASHSEED=0 -e TF_NUM_INTRAOP_THREADS=4 -e TF_NUM_INTEROP_THREADS=1 \
  -v $B/code/binary_function_similarity_rell:/repo:ro -v $V:/vuln -v $B/models/$A:/repo/runs/$A:ro \
  rell-gmn:cpu python /vuln/scripts/gmn_vuln.py --model /repo/runs/$A/gmn --features /vuln/feat/$A/graph_func_dict_opc_200.json \
  --functions /vuln/feat/$A/functions_gmn.csv --rows /vuln/pool/rows.csv --searches /vuln/pool/searches.csv \
  --output /vuln/scores/$A/gmn > $V/logs/${A}_gmn.log 2>&1
echo "$A gmn exit $?"
