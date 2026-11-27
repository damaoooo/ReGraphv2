#!/usr/bin/env bash
# 2026-11-13: finalize for queue_ghidra.txt (Ghidra-frontend .re asm, Qwen3-Embedding-0.6B, asm_norm instruction).
# Same as finalize_ocre.sh plus the MG rule (score_mg.sh): rows without a function in the .re get a fixed random unit
# vector (seed 0) instead of the all-zero merge row, i.e. they score as misses under the strict-greater rank rule.
# Scores: scores/cpu_seed42/by_label/qwen3emb06b_<kind>/<ds> (score_candidates.py unchanged), plus the per-dataset link.
# usage: finalize_ghidra.sh   (idempotent; scores every kind whose shards are all DONE and that is not scored yet)
set -uo pipefail
E=/artifact/rell/workspace/exp
Q=$E/qwen_clap
PY=/artifact/rell/.venv/bin/python
EMB=$E/code/qwen_eval/embed_qwen.py
SC=/artifact/rell/Scripts/scoring/score_candidates.py
awk 'NF{print $1, $2, $3, $5}' $Q/queue_ghidra.txt | sort -u | while read -r ds kind m n; do
  lab=qwen3emb06b_${kind}
  [ -f $E/scores/cpu_seed42/by_label/$lab/$ds/results.json ] && continue
  dirs=(); ok=1
  for ((s=0; s<n; s++)); do d=$Q/emb/${ds}_${kind}_${m}_u${s}of${n}; [ -f $d/DONE ] || ok=0; dirs+=($d); done
  [ $ok -eq 1 ] || { echo "not complete yet: $ds $kind"; continue; }
  out=$Q/emb/${ds}_${kind}_06b
  rows=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$ds/keys.parquet')))")
  if [ ! -f $out/full_embeddings.npy ]; then
    nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_$kind asm_norm $out --merge "${dirs[@]}" --full-size $rows > $Q/logs/merge_${ds}_${kind}.log 2>&1 \
      || { echo "merge FAIL $ds $kind"; continue; }
    $PY - <<PYX
import json, numpy as np
miss = json.load(open('$Q/pools/${ds}_$kind/build.json'))['rows_without_function']
e = np.load('$out/full_embeddings.npy', mmap_mode='r+'); rng = np.random.default_rng(0)
for i in miss: x = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = x / np.linalg.norm(x)
e.flush(); print('random vectors for rows without a function:', len(miss))
PYX
  fi
  rm -rf $E/scores/cpu_seed42/by_label/$lab/$ds.partial
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $SC $E/lists/cpu_seed42/$ds $out/full_embeddings.npy \
    $E/scores/cpu_seed42/by_label $lab --device cuda > $Q/logs/score_${ds}_$lab.log 2>&1 || { echo "score FAIL $ds $lab"; continue; }
  mkdir -p $E/scores/cpu_seed42/$ds
  ln -sfn ../by_label/$lab/$ds $E/scores/cpu_seed42/$ds/$lab
  echo "scored $ds $lab $(date -Is)"
done
