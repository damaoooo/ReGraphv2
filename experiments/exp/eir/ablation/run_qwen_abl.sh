#!/usr/bin/env bash
# S11: Qwen3-Embedding zero-shot embeddings for the new coreutils text pools on the local 5090 (embed_qwen.py
# unchanged, settings as S7: max_length 2048, token budget 65536 / 32768, flash_attention_2, bf16).
# Instruction kinds: asm pools use 'asm_norm'; EIR and O0 IR text use 'o0_ir_canon' (same instruction as oc_ir_canon,
# i.e. only the input differs). Starts after the CLAP / DEJINA EIR embeddings are done.
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
PY=/artifact/rell/.venv/bin/python
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_qwen.py
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/coreutils/keys.parquet')))")
until [ -f $A/emb/dejina_coreutils_EIR_pool/full_embeddings.npy ] || grep -q 'dejina exit' $A/logs/clap_dejina.done 2>/dev/null; do sleep 30; done
run() {  # pool kind model
  local pool=$1 kind=$2 m=$3 MODEL B
  if [ "$m" = 4b ]; then MODEL=/artifact/rell/workspace/models/Qwen3-Embedding-4B; B=32768
  else MODEL=Qwen/Qwen3-Embedding-0.6B; B=65536; fi
  out=$A/emb/qwen_${pool}_$m
  [ -f $out/full_embeddings.npy ] && { echo "skip $pool $m"; return; }
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $EMB $A/qwen_pools/coreutils_$pool $kind $out \
    --model $MODEL --token-budget $B --full-size $n > $A/logs/qwen_${pool}_$m.log 2>&1
  echo "$pool $m exit $?"
}
run eir_re_asm_norm asm_norm 06b
run oc_re_asm_norm asm_norm 06b
run eir_ir_canon o0_ir_canon 06b
run o0_ir_canon o0_ir_canon 06b
run eir_re_asm_norm asm_norm 4b
run oc_re_asm_norm asm_norm 4b
echo all done
