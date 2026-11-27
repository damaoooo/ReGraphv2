#!/usr/bin/env bash
# 2026-11-10: Qwen3-Embedding-0.6B (zero-shot, embed_qwen.py unchanged, kind asm_norm = same instruction as the Oc .re asm run)
# on the O0 .re / O3 .re asm pools (build_qwen_sets.py o0_re_asm_norm / o3_re_asm_norm), scored with score_candidates.py.
set -euo pipefail
E=/artifact/rell/workspace/exp; Q=$E/qwen_clap; PY=/artifact/rell/.venv/bin/python
for D in coreutils dataset1; do for v in o0 o3; do
  k=${v}_re_asm_norm; out=$Q/emb/${D}_${k}_06b; n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$D/keys.parquet')))")
  [ -f $out/full_embeddings.npy ] || HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $E/code/qwen_eval/embed_qwen.py $Q/pools/${D}_$k asm_norm $out --model Qwen/Qwen3-Embedding-0.6B --full-size $n
  $PY - <<PYX
import json, numpy as np
miss = json.load(open('$Q/pools/${D}_$k/build.json'))['rows_without_function']
p = '$out/full_embeddings.npy'; e = np.load(p, mmap_mode='r+'); rng = np.random.default_rng(0)
for i in miss: x = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = x / np.linalg.norm(x)
e.flush(); print('random vectors for rows without a function:', len(miss))
PYX
  CUDA_VISIBLE_DEVICES=0 $PY /artifact/rell/Scripts/scoring/score_candidates.py $E/lists/cpu_seed42/$D $out/full_embeddings.npy $E/scores/cpu_seed42/by_label qwen3emb06b_$k --device cuda
  echo "scored $D $k $(date -Is)"
done; done
echo "all done"
