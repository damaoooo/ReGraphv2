#!/usr/bin/env bash
# inline coreutils: Catalog1 + FSS on the inline pool, original and Oc (exp_inline copies of the main S5 scripts)
set -uo pipefail
B=/artifact/rell/workspace/exp_inline/baselines
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
cd $B
for V in original Oc; do
  ( nice -n 10 $PY scripts/features.py coreutils_$V 8 && FSS_CPUS=8 bash scripts/signatures_local.sh coreutils $V && bash scripts/sig_p10000.sh coreutils $V
    echo "coreutils $V rc=$? $(date -Is)" ) > logs/cu_sig_$V.log 2>&1 &
done
wait; echo "ALL DONE $(date -Is)"
