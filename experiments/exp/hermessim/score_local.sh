#!/usr/bin/env bash
# S6: score HermesSim pool embeddings on the local 5090 with the unchanged score_candidates.py (sha256 1866e945…,
# same file S4 uses for ReLL on gpu1), publish to scores/cpu_seed42/by_label/hermessim_<v>/<dataset> and link
# scores/cpu_seed42/<dataset>/hermessim_<v>.
# usage: score_local.sh <dataset>:<original|Oc> ...
set -uo pipefail
E=/artifact/rell/workspace/exp
SC=/artifact/rell/Scripts/scoring/score_candidates.py
for item in "$@"; do
  ds=${item%%:*} v=${item##*:} lab=hermessim_${v##*:}
  [ -d "$E/scores/cpu_seed42/by_label/$lab/$ds" ] && { echo "skip $item"; continue; }
  rm -rf "$E/scores/cpu_seed42/by_label/$lab/$ds.partial"
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 /artifact/rell/.venv/bin/python $SC \
    $E/lists/cpu_seed42/$ds $E/hermessim/emb/${ds}_${v}_pool.npy $E/scores/cpu_seed42/by_label $lab --device cuda \
    > $E/hermessim/score_${ds}_$v.log 2>&1
  echo "$item rc=$?"
  mkdir -p "$E/scores/cpu_seed42/$ds"
  ln -sfn "../by_label/$lab/$ds" "$E/scores/cpu_seed42/$ds/$lab"
done
