#!/usr/bin/env bash
# inline ablation: train HermesSim e00_major (SOG, 20 epochs, seed 11, last checkpoint) on the inline SOG; copy of exp/hermessim/train_hermes.sh (only the config / output names differ).
# input variant, after the GPU is released by ReLL (waits for the given EXIT_CODE file). The run also infers the
# Dataset-1 testing CSV at the end (tunning.run_test = last), exactly like 10-27.
# usage: train_hermes.sh <original|Oc> <work_root> <python> <gpu> <cpu_list> <wait_file>
set -uo pipefail
v=$1 H=$2 PY=$3 gpu=$4 cpus=$5 wait=$6
until [ -f "$wait" ]; do sleep 60; done
cd $H/code
out=$H/outputs/e00_major_inline_${v}_sog
mkdir -p $out; hostname > $out/HOST; date -Is > $out/STARTED
export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
nice -n 5 taskset -c $cpus $PY model/main.py --inputdir $H/dbs_$v --dataset one \
  --config model/configures/e00_major_inline_${v}.json -o $out > $out/train.log 2>&1
echo $? > $out/EXIT_CODE; date -Is > $out/FINISHED
