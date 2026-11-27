#!/usr/bin/env bash
# inline HermesSim: per input, D1 test embeddings (from training, run_test=last) + coreutils inference -> pool arrays ->
# score on the inline lists and the common lists (inline rows). Same scripts as exp/hermessim (S6), inline paths.
set -uo pipefail
H=/artifact/rell/workspace/exp_inline/hermessim; I=${H%/hermessim}; E=${I%_inline}
PY=/artifact/rell/.venv/bin/python; SC=/artifact/rell/Scripts/scoring/score_candidates.py
mkdir -p $H/emb; cd $H
for v in original Oc; do
  tr=$(ls -d $H/outputs/e00_major_inline_${v}_sog/Output-sog-pcode_sog-*)
  $PY to_pool.py dataset1 $v $tr/last/testing_Dataset-1.pkl $H/dbs_$v/Dataset-1/testing_Dataset-1.csv emb/dataset1_${v}_pool.npy || { echo "D1 to_pool FAIL $v"; continue; }
  python3 make_infer.py $v && bash infer_cu.sh $v && \
  $PY to_pool.py coreutils $v $H/infer_$v/coreutils/testing_coreutils.pkl $H/dbs_$v/coreutils/testing_coreutils.csv emb/coreutils_${v}_pool.npy || { echo "coreutils infer FAIL $v"; continue; }
  for ds in dataset1 coreutils; do
    CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/$ds emb/${ds}_${v}_pool.npy $I/scores/by_label hermessim_$v --device cuda > score_inline_${ds}_$v.log 2>&1 || echo "score FAIL inline $ds $v"
    CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/$ds emb/${ds}_${v}_pool.npy $E/scores/cpu_seed42_inline_common/inline hermessim_$v --device cuda > score_common_${ds}_$v.log 2>&1 || echo "score FAIL common $ds $v"
  done
  echo "$v done $(date -Is)"
done
echo "ALL DONE $(date -Is)"
