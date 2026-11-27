#!/usr/bin/env bash
# S4: score queued ReLL pool embeddings one at a time on CPU (8 threads, nice), after the given wait-for files exist.
# usage: score_queue.sh <dataset>:<level> ...   (emb/<dataset>_<level>_pool.npy -> scores/cpu_seed42/by_label/rell_<level>/<dataset>)
set -uo pipefail
E=/artifact/rell/workspace/exp
PY=/artifact/rell/.venv/bin/python
SC=/artifact/rell/Scripts/scoring/score_candidates.py
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
for item in "$@"; do
  ds=${item%%:*} L=${item##*:}
  out=$E/scores/cpu_seed42/by_label/rell_$L/$ds
  [ -d "$out" ] && { echo "skip $item (published)"; continue; }
  rm -rf "$out.partial"
  nice $PY $SC $E/lists/cpu_seed42/$ds $E/rell/emb/${ds}_${L}_pool.npy $E/scores/cpu_seed42/by_label rell_$L --device cpu \
    > $E/rell/score_${ds}_${L}.log 2>&1
  echo "$item rc=$?"
  mkdir -p $E/scores/cpu_seed42/$ds
  ln -sfn ../by_label/rell_$L/$ds $E/scores/cpu_seed42/$ds/rell_$L
done
