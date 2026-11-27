#!/usr/bin/env bash
# S3: publish cpu_seed42_dejina lists for both datasets, then run the legality/determinism tests on each.
set -uo pipefail
S=/artifact/rell/workspace/exp/s3/sample_dejina.py
PY=/artifact/rell/.venv/bin/python
R=/artifact/rell/workspace/exp/lists/cpu_seed42_dejina
L=/artifact/rell/workspace/exp/logs
mkdir -p $R
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for s in dataset1 coreutils; do
  ( nice $PY $S publish $s $R > $L/publish_r2b_$s.log 2>&1 && nice $PY $S test $R/$s > $L/test_r2b_$s.log 2>&1; echo "$s exit $?" ) &
done
wait
tail -2 $L/test_dejina_dataset1.log $L/test_dejina_coreutils.log
