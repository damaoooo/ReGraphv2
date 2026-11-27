#!/usr/bin/env bash
# inline coreutils: Qwen3-Embedding 0.6B and 4B on asm_norm and oc_ir_canon (as S7: embed_qwen.py, same instructions and
# token budgets), then score on (a) the inline pool lists and (b) the common-subset lists in inline row space.
set -uo pipefail
I=/artifact/rell/workspace/exp_inline; E=${I%_inline}; Q=$I/qwen_clap
PY=/artifact/rell/.venv/bin/python; EMB=$E/code/qwen_eval/embed_qwen.py; SC=/artifact/rell/Scripts/scoring/score_candidates.py
M4=/artifact/rell/workspace/models/Qwen3-Embedding-4B
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$I/pools/coreutils/keys.parquet')))")
for m in 06b 4b; do for k in asm_norm oc_ir_canon; do
  if [ $m = 4b ]; then MODEL=$M4; B=32768; P=qwen3emb4b; else MODEL=Qwen/Qwen3-Embedding-0.6B; B=65536; P=qwen3emb06b; fi
  out=$Q/emb/coreutils_${k}_$m
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $EMB $Q/pools/coreutils_$k $k $out --model $MODEL --token-budget $B --full-size $n > $Q/logs/embed_coreutils_${k}_$m.log 2>&1 || { echo "embed FAIL $k $m"; continue; }
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/coreutils $out/full_embeddings.npy $I/scores/by_label ${P}_$k --device cuda > $Q/logs/score_inline_${P}_$k.log 2>&1 || echo "score FAIL inline $P $k"
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/coreutils $out/full_embeddings.npy $E/scores/cpu_seed42_inline_common/inline ${P}_$k --device cuda > $Q/logs/score_common_${P}_$k.log 2>&1 || echo "score FAIL common $P $k"
  echo "done $m $k $(date -Is)"
done; done
echo "ALL DONE $(date -Is)"
