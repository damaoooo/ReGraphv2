#!/usr/bin/env bash
# S12 HermesSim Ghidra lift (lift_cluster plan/run/check, as s6_hermes/localtest/run_localtest.sh and the S6 request:
# .re with --binary-suffix .re and --clear-data-in-blocks). Preprocessing: run_hermes_pp.sh.
# usage: run_hermes_lift.sh <original|Oc>
set -uo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
T=$V/hermes
H=/artifact/HermesSim-cluster
PY=/home/user/miniconda3/envs/hermessim/bin/python
JAR=/home/user/HermesSim-coreutils/bin/gsat-1.0-opt.jar
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HERMES_WORKERS=2 PYTHONDONTWRITEBYTECODE=1
mkdir -p $T/tmp
extra=(); cd_flag=(); fa=()
[ $A = Oc ] && { extra=(--binary-suffix .re); cd_flag=(--clear-data-in-blocks); fa=(--force-arch x); }
$PY -B $H/lifting/lift_cluster.py plan --cfg_summary $T/cfg_summary/$A --binaries_root $T/roots/$A "${extra[@]}" \
  --output_dir $T/lift/$A --jobs $T/jobs_$A.jsonl || exit 1
nice $PY -B $H/lifting/lift_cluster.py run --jobs $T/jobs_$A.jsonl --output_dir $T/lift/$A --jar $JAR --java java \
  --shard 0 --num-shards 1 --cores 2 --threads 1 --heap-gb 16 --analysis-timeout 14400 --mem-gb 48 \
  --local-tmp $T/tmp "${cd_flag[@]}" > $V/logs/hermes_lift_$A.log 2>&1
$PY -B $H/lifting/lift_cluster.py check --jobs $T/jobs_$A.jsonl --output_dir $T/lift/$A >> $V/logs/hermes_lift_$A.log 2>&1
echo "$A hermes lift done"
