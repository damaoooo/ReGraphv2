#!/usr/bin/env bash
# S6: coreutils inference with the HermesSim model of variant v on the local 5090 (CPUs 0-7).
# usage: infer_cu.sh <original|Oc>
set -uo pipefail
v=$1
H=/artifact/rell/workspace/exp_inline/hermessim
cd $H/code
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
s=$(date +%s)
nice -n 5 taskset -c 0-7 /artifact/HermesSim-cluster/.venv/bin/python -B model/main.py \
  --dataset one --config $H/infer_$v/infer.json -o $H/infer_$v --inputdir $H/dbs_$v > $H/infer_$v/infer.log 2>&1
echo "$v exit=$? elapsed=$(( $(date +%s) - s ))s"
