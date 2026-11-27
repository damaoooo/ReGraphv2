#!/usr/bin/env bash
# inline Dataset-1: test-pool features + Catalog1/FSS, original and Oc (the pool exists now; train/val extraction redone
# identically by features.py, already shipped to pve)
set -uo pipefail
B=/artifact/rell/workspace/exp_inline/baselines
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
cd $B
for V in original Oc; do
  ( nice -n 10 $PY scripts/features.py dataset1_$V 8 && FSS_CPUS=8 bash scripts/signatures_local.sh dataset1 $V && bash scripts/sig_p10000.sh dataset1 $V
    echo "dataset1 $V rc=$? $(date -Is)" ) > logs/d1_sig_$V.log 2>&1 &
done
wait; echo "ALL DONE $(date -Is)"
