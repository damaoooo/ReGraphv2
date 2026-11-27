#!/usr/bin/env bash
# 2026-11-10: Catalog1 / FSS on the O0 .re or O3 .re test pool: features -> FSS hashing -> tables -> Pool100, then Pool10000.
# usage: relevel_sig.sh <dataset> <O0|O3>
set -euo pipefail
D=$1; V=$2
B=/artifact/rell/workspace/exp/baselines
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
cd $B
export ALLOW_MISSING=1  # rows without a function in the .re, or without a valid Catalog1 signature: scored as misses (score.py)
nice -n 10 $PY scripts/features.py ${D}_$V 8
FSS_CPUS=8 bash scripts/signatures_local.sh $D $V
echo "pool100 done $(date -Is)"
bash scripts/sig_p10000.sh $D $V; echo "all done $(date -Is)"
