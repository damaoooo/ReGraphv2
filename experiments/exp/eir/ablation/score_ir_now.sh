#!/usr/bin/env bash
# S11: score the Qwen 0.6B IR labels now (their embeddings are ready) instead of waiting behind the 4B asm embeddings
# in score_vec.sh; same command as score_vec.sh, which then skips these labels (results.json present).
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
PY=/artifact/rell/.venv/bin/python
SC=/artifact/rell/Scripts/scoring/score_candidates.py
L=$E/lists/cpu_seed42_eir/coreutils
S=$E/scores/cpu_seed42_eir
for j in "qwen06b_ir_EIR $A/emb/qwen_eir_ir_canon_06b/full_embeddings.npy" "qwen06b_ir_O0 $A/emb/qwen_o0_ir_canon_06b/full_embeddings.npy" \
         "qwen06b_ir_Oc $E/qwen_clap/emb/coreutils_oc_ir_canon_06b/full_embeddings.npy"; do
  set -- $j; lab=$1 emb=$2
  [ -f $S/by_label/$lab/coreutils/results.json ] && { echo "skip $lab"; continue; }
  rm -rf $S/by_label/$lab/coreutils.partial
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-3 $PY $SC $L $emb $S/by_label $lab --device cuda > $A/logs/score_$lab.log 2>&1 \
    && ln -sfn ../by_label/$lab/coreutils $S/coreutils/$lab && echo "scored $lab" || echo "FAIL $lab"
done
