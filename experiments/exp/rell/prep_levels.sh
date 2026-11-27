#!/usr/bin/env bash
# S4: for each level, cut Dataset-1 pool embeddings (build_pool_emb.py) and build the coreutils pool subset (cu_subset.py).
# Embedding source: rell/runs/<l>/test_embeddings.npy, or the local r2-train run dir for Oc / Os.
# usage: prep_levels.sh <level>...
set -euo pipefail
E=/artifact/rell/workspace/exp/rell
PY=/artifact/rell/.venv/bin/python
export OMP_NUM_THREADS=4
cd "$E"
for L in "$@"; do
  l=${L,,}
  src=$E/runs/$l/test_embeddings.npy
  [ -f "$src" ] || src=/artifact/rell/runs/dataset1_${l}_fused/test_embeddings.npy
  [ -f "emb/dataset1_${L}_pool.npy" ] || nice $PY build_pool_emb.py dataset1 "$L" "$src" "/artifact/rell/workspace/data/Dataset-1-$L-fused/test_final_set" "emb/dataset1_${L}_pool.npy"
  [ -d "cu_subsets/$L" ] || nice $PY cu_subset.py "$L" "cu_subsets/$L" 2>&1 | tail -1
done
