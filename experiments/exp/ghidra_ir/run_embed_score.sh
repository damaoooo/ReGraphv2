#!/usr/bin/env bash
# Qwen3-Embedding-0.6B on coreutils_goc_ir_canon, exactly as score_ghidra.sh does for the .re tiers but kind oc_ir_canon
# (the instruction of the Hex-Rays Oc IR run); random vectors for rows without Ghidra Oc IR; score_candidates.py unchanged.
set -uo pipefail
E=/artifact/rell/workspace/exp; PY=/artifact/rell/.venv/bin/python
Q=$E/qwen_clap; k=goc_ir_canon; out=$Q/emb/coreutils_${k}_06b
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $E/code/qwen_eval/embed_qwen.py $Q/pools/coreutils_$k oc_ir_canon $out --model Qwen/Qwen3-Embedding-0.6B --full-size 45707
$PY - <<PYX
import json, numpy as np
miss = json.load(open('$Q/pools/coreutils_$k/build.json'))['rows_without_function']
e = np.load('$out/full_embeddings.npy', mmap_mode='r+'); rng = np.random.default_rng(0)
for i in miss: x = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = x / np.linalg.norm(x)
e.flush(); print('random vectors for rows without a function:', len(miss))
PYX
CUDA_VISIBLE_DEVICES=0 $PY /artifact/rell/Scripts/scoring/score_candidates.py $E/lists/cpu_seed42/coreutils $out/full_embeddings.npy $E/scores/cpu_seed42/by_label qwen3emb06b_$k --device cuda
echo "ALL DONE $(date -Is)"
