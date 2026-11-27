#!/usr/bin/env bash
# S12 Qwen3-Embedding zero-shot (embed_qwen.py unchanged, settings of qwen_clap/scripts/embed_score_local.sh: max_length 2048,
# token budget 65536 for 0.6B / 32768 for 4B, bf16, last-token pooling, L2 norm) on the vuln text pools, local 5090;
# then feature dirs (functions.csv + embeddings.npy) for sims_vuln.py.
set -uo pipefail
V=/artifact/rell/workspace/exp/vuln
PY=/artifact/rell/.venv/bin/python
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_qwen.py
N=$($PY -c "import pandas as pd;print(len(pd.read_csv('$V/pool/rows.csv')))")
for m in 06b 4b; do
  if [ $m = 4b ]; then MODEL=/artifact/rell/workspace/models/Qwen3-Embedding-4B; B=32768
  else MODEL=Qwen/Qwen3-Embedding-0.6B; B=65536; fi
  for pool in asm_norm_original asm_norm_Oc oc_ir_canon; do
    kind=asm_norm; [ $pool = oc_ir_canon ] && kind=oc_ir_canon
    out=$V/emb/qwen_${m}_$pool
    if [ ! -f $out/full_embeddings.npy ]; then
      HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-3 $PY $EMB $V/qwen/pools/$pool $kind $out --model $MODEL \
        --token-budget $B --full-size $N > $V/logs/emb_qwen_${m}_$pool.log 2>&1 || { echo "FAIL $m $pool"; continue; }
    fi
    $PY -c "
import numpy as np, pandas as pd
from datasets import load_from_disk
r = np.array(load_from_disk('$V/qwen/pools/$pool')['full_pool_index'])
full = np.load('$out/full_embeddings.npy')
pd.DataFrame({'full_pool_index': r}).to_csv('$out/functions.csv', index=False)
np.save('$out/embeddings.npy', full[r])
print('$m $pool rows', len(r))"
  done
done
