#!/usr/bin/env bash
# S11 B: score ReLL (trained O0 / Oc models, no training here) on the ablation lists cpu_seed42_eir/coreutils with the
# same score_candidates.py as all results. usage: score_rell_eir.sh <label>:<pool_emb.npy> ...
# Labels: rell_O0_O0 / rell_Oc_Oc = existing coreutils pool embeddings (rell/emb/coreutils_{O0,Oc}_pool.npy);
# rell_O0_EIR / rell_Oc_EIR = the same models on the EIR body-first fused set.
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
PY=/artifact/rell/.venv/bin/python
SC=/artifact/rell/Scripts/scoring/score_candidates.py
S=$E/scores/cpu_seed42_eir
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
mkdir -p $S/coreutils $A/logs
for item in "$@"; do
  lab=${item%%:*} emb=${item#*:}
  [ -f $S/by_label/$lab/coreutils/results.json ] && { echo "skip $lab"; continue; }
  rm -rf $S/by_label/$lab/coreutils.partial
  nice $PY $SC $E/lists/cpu_seed42_eir/coreutils $emb $S/by_label $lab --device cpu > $A/logs/score_$lab.log 2>&1 \
    && ln -sfn ../by_label/$lab/coreutils $S/coreutils/$lab && echo "scored $lab" || echo "FAIL $lab"
done
