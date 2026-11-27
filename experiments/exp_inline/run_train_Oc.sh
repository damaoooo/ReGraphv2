#!/usr/bin/env bash
# inline Dataset-1, Oc input: train/val extraction -> fix_complete -> push code -> train on pve2 (main S5 settings)
set -uo pipefail
B=/artifact/rell/workspace/exp_inline/baselines
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
cd $B
nice -n 10 $PY scripts/features.py dataset1_Oc 8 > logs/features_dataset1_Oc.log 2>&1 || { echo "features FAIL"; exit 1; }
echo "features done $(date -Is)"
bash scripts/launch_train.sh Oc > logs/launch_train_Oc.log 2>&1 || { echo "launch FAIL"; exit 1; }
echo "launched on pve2 $(date -Is)"; tail -2 logs/launch_train_Oc.log
