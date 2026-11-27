#!/usr/bin/env bash
# S3: publish cpu_seed42 lists for both datasets, then run the legality/determinism tests on each.
set -uo pipefail
S=/artifact/rell/workspace/exp/s3/sample.py
PY=/artifact/rell/.venv/bin/python
R=/artifact/rell/workspace/exp/lists/cpu_seed42
L=/artifact/rell/workspace/exp/logs
mkdir -p $R
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in dataset1 coreutils; do
  ( nice $PY $S publish $s $R > $L/publish_$s.log 2>&1 && nice $PY $S test $R/$s > $L/test_$s.log 2>&1; echo "$s exit $?" ) &
done
wait
tail -2 $L/test_dataset1.log $L/test_coreutils.log
