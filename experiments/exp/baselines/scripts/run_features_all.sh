#!/usr/bin/env bash
# S5 step 1 for the remaining groups, one group at a time, 6 workers (local light-work budget: <= 8 threads), nice.
cd /artifact/rell/workspace/exp/baselines || exit 1
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
for g in coreutils_Oc dataset1_Oc dataset1_original; do
  nice -n 10 $PY scripts/features.py $g 6 > logs/features_$g.log 2>&1
  echo $? > logs/features_$g.exit
done
