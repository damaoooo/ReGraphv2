#!/usr/bin/env bash
# S12 ReLL Oc inference (no training): rell/infer_set embedded with the Oc model (runs/dataset1_oc_fused/
# model_cfg_ddg) through rell/infer_subset.py (evaluation.export_resumable_embeddings, max_length 2048, CFG + DDG),
# r2-train code (422068a), local 5090; then emb/rell_Oc (functions.csv + embeddings.npy, rows = vuln rows).
set -euo pipefail
V=/artifact/rell/workspace/exp/vuln
R=/artifact/rell
M=$R/runs/dataset1_oc_fused/model_cfg_ddg
PY=/artifact/rell/.venv/bin/python
mkdir -p $V/emb/rell_Oc
[ -f $V/emb/rell_Oc/raw.npy ] || CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-3 $PY /artifact/rell/workspace/exp/rell/infer_subset.py \
  $R $V/rell/infer_set $M $V/emb/rell_Oc/raw.npy 8 > $V/logs/rell_infer.log 2>&1
$PY - <<EOF
import numpy as np, pandas as pd
s = pd.read_csv('$V/rell/infer_set_rows.csv')
X = np.load('$V/emb/rell_Oc/raw.npy')
assert len(X) == len(s) and np.isfinite(X).all()
pd.DataFrame({'full_pool_index': s.row}).to_csv('$V/emb/rell_Oc/functions.csv', index=False)
np.save('$V/emb/rell_Oc/embeddings.npy', X)
print('rell rows', len(s), 'dim', X.shape[1])
EOF
