#!/usr/bin/env bash
# inline coreutils: signatures + scoring only (features.py already complete for both variants)
set -uo pipefail
B=/artifact/rell/workspace/exp_inline/baselines
cd $B
for V in original Oc; do
  ( FSS_CPUS=8 bash scripts/signatures_local.sh coreutils $V && bash scripts/sig_p10000.sh coreutils $V
    echo "coreutils $V rc=$? $(date -Is)" ) > logs/cu_sig2_$V.log 2>&1 &
done
wait; echo "ALL DONE $(date -Is)"
