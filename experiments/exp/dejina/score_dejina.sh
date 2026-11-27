#!/usr/bin/env bash
# Score the existing DEJINA pool embeddings on cpu_seed42_dejina (pool r2 minus DEJINA decompile failures), Pool100 and
# Pool10000, with score_candidates.py (sha256 1866e945...) on the local 5090; links per dataset.
set -uo pipefail
E=/artifact/rell/workspace/exp
SC=/artifact/rell/Scripts/scoring/score_candidates.py
PY=/artifact/rell/.venv/bin/python
sha256sum $SC
mkdir -p $E/scores/cpu_seed42_dejina/by_label
for ds in dataset1 coreutils; do
  mkdir -p $E/scores/cpu_seed42_dejina/$ds
  for v in original Oc; do
    lab=dejina_zs_$v
    rm -rf $E/scores/cpu_seed42_dejina/by_label/$lab/$ds.partial
    CUDA_VISIBLE_DEVICES=0 nice $PY $SC $E/lists/cpu_seed42_dejina/$ds $E/dejina/emb/${ds}_${v}_pool/full_embeddings.npy \
      $E/scores/cpu_seed42_dejina/by_label $lab --device cuda > $E/dejina/logs/score_r2b_${ds}_$v.log 2>&1 \
      || { echo "score FAIL ${ds}_$v"; continue; }
    ln -sfn ../by_label/$lab/$ds $E/scores/cpu_seed42_dejina/$ds/$lab
    echo "scored ${ds}_$v $(date -Is)"
  done
done
