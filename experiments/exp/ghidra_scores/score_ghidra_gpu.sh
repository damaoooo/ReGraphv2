#!/usr/bin/env bash
# GPU part only (CLAP + Qwen 0.6B) of score_ghidra.sh; waits until features.py has finished for the tier
# Same scripts/settings as the O0/O3 relevel runs; scorer score_candidates.py unchanged.
set -uo pipefail
D=$1; V=$2; k=$(echo $V | tr A-Z a-z)_re_asm_norm
until [ -f /artifact/rell/workspace/exp/baselines/pool/$D/$V/complete.json ]; do sleep 60; done
E=/artifact/rell/workspace/exp; PY=/artifact/rell/.venv/bin/python
bash $E/relevel/clap_relevel.sh $D $V; echo "clap done $D $(date -Is)"
cd $E && $PY qwen_clap/scripts/build_qwen_sets.py $D $k --workers 16 && echo "qwen set built $(date -Is)"
Q=$E/qwen_clap; out=$Q/emb/${D}_${k}_06b; n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$D/keys.parquet')))")
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $E/code/qwen_eval/embed_qwen.py $Q/pools/${D}_$k asm_norm $out --model Qwen/Qwen3-Embedding-0.6B --full-size $n
$PY - <<PYX
import json, numpy as np
miss = json.load(open('$Q/pools/${D}_$k/build.json'))['rows_without_function']
e = np.load('$out/full_embeddings.npy', mmap_mode='r+'); rng = np.random.default_rng(0)
for i in miss: x = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = x / np.linalg.norm(x)
e.flush(); print('random vectors for rows without a function:', len(miss))
PYX
CUDA_VISIBLE_DEVICES=0 $PY /artifact/rell/Scripts/scoring/score_candidates.py $E/lists/cpu_seed42/$D $out/full_embeddings.npy $E/scores/cpu_seed42/by_label qwen3emb06b_$k --device cuda
echo "ALL DONE $D $(date -Is)"
