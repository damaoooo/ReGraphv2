#!/usr/bin/env bash
# Talos IDA features (rell.ida from the S2 package, --all-functions, Catalog1 128) for one variant: original | Oc
set -uo pipefail
VAR=$1
V=/artifact/rell/workspace/exp/vuln
P=/artifact/rell/workspace/exp/cluster_request/pkg/rell_ida
PY=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
export IDADIR=/home/user/ida-pro-9.4 CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export IDAUSR=$V/idausr
cd "$P"
$PY -m rell.ida --manifest $V/talos/manifest_$VAR.json --output $V/talos/out_$VAR --stage all --all-functions \
  --signature-sizes 128 --workers ${WORKERS:-1} --license-slots ${WORKERS:-1} --memory-gib 16 --timeout 72000 \
  --capstone-library-dir /artifact/rell/baseline/binary_function_similarity_rell/artifacts/vendor/capstone-3.0.4 \
  > $V/logs/2b_talos_$VAR.log 2>&1
echo "exit=$?"
