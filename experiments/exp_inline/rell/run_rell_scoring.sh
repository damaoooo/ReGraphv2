#!/usr/bin/env bash
# inline ReLL Oc: wait for the retrained model's Dataset-1 test embeddings, then (1) D1 pool embeddings + scoring,
# (2) coreutils pool inference with the same model + scoring. Same scripts as the main S4 (exp/rell), inline paths.
set -uo pipefail
I=/artifact/rell/workspace/exp_inline; E=${I%_inline}; R=$I/rell; RUN=$I/rell_root/runs/dataset1_oc_fused
PY=/artifact/rell/.venv/bin/python; SC=/artifact/rell/Scripts/scoring/score_candidates.py
mkdir -p $R/emb
until [ -f $RUN/test_results.md ]; do sleep 60; done
cd $R
$PY build_pool_emb.py dataset1 Oc $RUN/test_embeddings.npy /artifact/rell/workspace/data/Dataset-1-inline-Oc-fused/test_final_set emb/dataset1_Oc_pool.npy && \
CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/dataset1 emb/dataset1_Oc_pool.npy $I/scores/by_label rell_Oc --device cuda && \
CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/dataset1 emb/dataset1_Oc_pool.npy $E/scores/cpu_seed42_inline_common/inline rell_Oc --device cuda \
  && echo "dataset1 done $(date -Is)" || echo "dataset1 FAIL"
CUDA_VISIBLE_DEVICES=0 nice $PY infer_subset.py $I/rell_root cu_Oc $RUN/model_cfg_ddg emb/cu_Oc_emb.npy 8 && \
$PY norm_pool.py coreutils emb/cu_Oc_emb.npy emb/coreutils_Oc_pool.npy && \
CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/coreutils emb/coreutils_Oc_pool.npy $I/scores/by_label rell_Oc --device cuda && \
CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/coreutils emb/coreutils_Oc_pool.npy $E/scores/cpu_seed42_inline_common/inline rell_Oc --device cuda \
  && echo "coreutils done $(date -Is)" || echo "coreutils FAIL"
echo "ALL DONE $(date -Is)"
