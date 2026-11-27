#!/usr/bin/env bash
# S12 CLAP / DEJINA zero-shot embeddings of the vuln exports with clap_dejina/embed.py unchanged (as qwen_clap/scripts/
# run_clap_gpu2.sh and dejina/run_dejina.sh), local 5090; then feature dirs (functions.csv + embeddings.npy) for sims_vuln.py.
set -euo pipefail
V=/artifact/rell/workspace/exp/vuln
CD=/artifact/rell/workspace/exp/code/clap_dejina
PY=/artifact/rell/.venv/bin/python
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
for kind in clap dejina; do for arm in original Oc; do
  out=$V/emb/${kind}_$arm
  [ -f $out/embeddings.npy ] || nice taskset -c 0-3 $PY $CD/embed.py embed $kind $V/ida/$kind/$arm $out > $V/logs/emb_${kind}_$arm.log 2>&1
  $PY -c "
import numpy as np, pandas as pd
r = np.load('$out/rows.npy'); pd.DataFrame({'full_pool_index': r}).to_csv('$out/functions.csv', index=False)
print('$kind $arm rows', len(r))"
done; done
