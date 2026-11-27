#!/usr/bin/env bash
# 2026-11-10: Qwen 0.6B on O0/O3 .re asm, 6 GPUs, then merge, random vectors for rows without a function, score.
Q=/artifact/rell/workspace/exp/qwen_clap; E=/artifact/rell/workspace/exp; PY=/artifact/rell/.venv/bin/python
cd $Q
for hg in local:0 gpu1:0 gpu2:1 pve1:0 pve2:0 gpu2:0; do h=${hg%%:*}; g=${hg#*:}; bash scripts/worker_rl.sh $h $g > logs/worker_rl_${h}_$g.log 2>&1 & sleep 15; done
wait; echo "workers finished $(date -Is)"
for D in coreutils dataset1; do for k in o0_re_asm_norm o3_re_asm_norm; do
  n=24; [ $D = coreutils ] && n=2
  dirs=(); for ((s=0;s<n;s++)); do dirs+=($Q/emb/${D}_${k}_06b_u${s}of$n); done
  rows=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$D/keys.parquet')))"); out=$Q/emb/${D}_${k}_06b
  EMB_X=1 $PY $E/code/qwen_eval/embed_qwen.py $Q/pools/${D}_$k $k $out --merge "${dirs[@]}" --full-size $rows > logs/merge_${D}_${k}_06b.log 2>&1 || { echo "merge FAIL $D $k"; continue; }
  $PY - <<PYX
import json, numpy as np
miss = json.load(open('$Q/pools/${D}_$k/build.json'))['rows_without_function']
e = np.load('$out/full_embeddings.npy', mmap_mode='r+'); rng = np.random.default_rng(0)
for i in miss: x = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = x / np.linalg.norm(x)
e.flush(); print('$D $k random vectors for rows without a function:', len(miss))
PYX
  CUDA_VISIBLE_DEVICES=0 $PY /artifact/rell/Scripts/scoring/score_candidates.py $E/lists/cpu_seed42/$D $out/full_embeddings.npy $E/scores/cpu_seed42/by_label qwen3emb06b_$k --device cuda > logs/score_${D}_qwen3emb06b_$k.log 2>&1 && echo "scored $D $k $(date -Is)" || echo "score FAIL $D $k"
done; done
echo "finalize finished $(date -Is)"
