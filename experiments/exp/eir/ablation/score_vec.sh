#!/usr/bin/env bash
# S11: score every embedding method x tier on cpu_seed42_eir/coreutils with the same score_candidates.py
# (sha256 1866e945...) as all results, Pool100 + Pool10000. Waits for each embedding file. Output:
# scores/cpu_seed42_eir/by_label/<label>/coreutils, linked from scores/cpu_seed42_eir/coreutils/<label>.
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
PY=/artifact/rell/.venv/bin/python
SC=/artifact/rell/Scripts/scoring/score_candidates.py
L=$E/lists/cpu_seed42_eir/coreutils
S=$E/scores/cpu_seed42_eir
Q=$E/qwen_clap/emb
declare -a JOBS=(
  "clap_original $Q/clap_coreutils_original/full_embeddings.npy"
  "clap_EIR $A/emb/clap_coreutils_EIR_pool/full_embeddings.npy"
  "clap_Oc $Q/clap_coreutils_Oc/full_embeddings.npy"
  "dejina_original $E/dejina/emb/coreutils_original_pool/full_embeddings.npy"
  "dejina_EIR $A/emb/dejina_coreutils_EIR_pool/full_embeddings.npy"
  "dejina_Oc $E/dejina/emb/coreutils_Oc_pool/full_embeddings.npy"
  "qwen06b_asm_original $Q/coreutils_asm_norm_06b/full_embeddings.npy"
  "qwen06b_asm_EIR $A/emb/qwen_eir_re_asm_norm_06b/full_embeddings.npy"
  "qwen06b_asm_Oc $A/emb/qwen_oc_re_asm_norm_06b/full_embeddings.npy"
  "qwen4b_asm_original $Q/coreutils_asm_norm_4b/full_embeddings.npy"
  "qwen4b_asm_EIR $A/emb/qwen_eir_re_asm_norm_4b/full_embeddings.npy"
  "qwen4b_asm_Oc $A/emb/qwen_oc_re_asm_norm_4b/full_embeddings.npy"
  "qwen06b_ir_EIR $A/emb/qwen_eir_ir_canon_06b/full_embeddings.npy"
  "qwen06b_ir_O0 $A/emb/qwen_o0_ir_canon_06b/full_embeddings.npy"
  "qwen06b_ir_Oc $Q/coreutils_oc_ir_canon_06b/full_embeddings.npy"
)
mkdir -p $S/coreutils $A/logs
for j in "${JOBS[@]}"; do
  set -- $j; lab=$1 emb=$2
  [ -f $S/by_label/$lab/coreutils/results.json ] && { echo "skip $lab"; continue; }
  until [ -f $emb ]; do sleep 60; done
  rm -rf $S/by_label/$lab/coreutils.partial
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-3 $PY $SC $L $emb $S/by_label $lab --device cuda > $A/logs/score_$lab.log 2>&1 \
    && ln -sfn ../by_label/$lab/coreutils $S/coreutils/$lab && echo "scored $lab" || echo "FAIL $lab"
done
echo all scored
