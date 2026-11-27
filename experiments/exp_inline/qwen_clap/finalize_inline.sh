#!/usr/bin/env bash
# inline: merge Qwen shards of every (dataset, kind, model) in queue.txt whose shards are all DONE, then score on
# (a) lists/cpu_seed42_inline/<ds> -> exp_inline/scores/by_label and (b) the common lists in inline row space ->
# exp/scores/cpu_seed42_inline_common/inline. Idempotent.
set -uo pipefail
I=/artifact/rell/workspace/exp_inline; E=${I%_inline}; Q=$I/qwen_clap
PY=/artifact/rell/.venv/bin/python; EMB=$E/code/qwen_eval/embed_qwen.py; SC=/artifact/rell/Scripts/scoring/score_candidates.py
awk 'NF{print $1, $2, $3, $5}' $Q/queue.txt | sort -u | while read -r ds kind m n; do
  P=qwen3emb06b; [ $m = 4b ] && P=qwen3emb4b; lab=${P}_$kind
  [ -f $I/scores/by_label/$lab/$ds/results.json ] && [ -f $E/scores/cpu_seed42_inline_common/inline/$lab/$ds/results.json ] && continue
  dirs=(); ok=1
  for ((s=0; s<n; s++)); do d=$Q/emb/${ds}_${kind}_${m}_u${s}of${n}; [ -f $d/DONE ] || ok=0; dirs+=($d); done
  [ $ok -eq 1 ] || { echo "not complete: $ds $kind $m"; continue; }
  out=$Q/emb/${ds}_${kind}_$m
  rows=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$I/pools/$ds/keys.parquet')))")
  [ -f $out/full_embeddings.npy ] || nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_$kind $kind $out --merge "${dirs[@]}" --full-size $rows > $Q/logs/merge_${ds}_${kind}_$m.log 2>&1 || { echo "merge FAIL $ds $kind $m"; continue; }
  [ -f $I/scores/by_label/$lab/$ds/results.json ] || { rm -rf $I/scores/by_label/$lab/$ds.partial; CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/$ds $out/full_embeddings.npy $I/scores/by_label $lab --device cuda > $Q/logs/score_inline_${ds}_$lab.log 2>&1 || echo "score FAIL inline $ds $lab"; }
  [ -f $E/scores/cpu_seed42_inline_common/inline/$lab/$ds/results.json ] || { rm -rf $E/scores/cpu_seed42_inline_common/inline/$lab/$ds.partial; CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/$ds $out/full_embeddings.npy $E/scores/cpu_seed42_inline_common/inline $lab --device cuda > $Q/logs/score_common_${ds}_$lab.log 2>&1 || echo "score FAIL common $ds $lab"; }
  echo "scored $ds $lab $(date -Is)"
done
