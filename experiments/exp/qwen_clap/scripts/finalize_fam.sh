#!/usr/bin/env bash
# S15 (2026-11-09): copy of finalize_8b.sh for queue_fam.txt (labels <model>_<kind>). Original header follows.
# S7: for every (dataset, kind, model) in queue.txt whose shards are all DONE and that is not scored yet:
# merge the shards (embed_qwen.py --merge --full-size <pool rows>, pool row = full_pool_index) and score on the local
# 5090 (only if it is idle of other S7 work: called from the local worker chain) with score_candidates.py (1866e945...).
# usage: finalize.sh
set -uo pipefail
E=/artifact/rell/workspace/exp
Q=$E/qwen_clap
PY=/artifact/rell/.venv/bin/python
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_family.py
SC=/artifact/rell/Scripts/scoring/score_candidates.py
awk 'NF{print $1, $2, $3, $5}' $Q/queue_fam.txt | sort -u | while read -r ds kind m n; do
  case $m in jina05b) P=jinacode05b;; jina15b) P=jinacode15b;; codex400m) P=codexembed400m;; codex2bs) P=codexembed2b;; *) continue;; esac
  lab=${P}_${kind}
  [ -f $E/scores/cpu_seed42/by_label/$lab/$ds/results.json ] && continue
  dirs=(); ok=1
  for ((s=0; s<n; s++)); do d=$Q/emb/${ds}_${kind}_${m}_u${s}of${n}; [ -f $d/DONE ] || ok=0; dirs+=($d); done
  [ $ok -eq 1 ] || continue
  out=$Q/emb/${ds}_${kind}_${m}
  rows=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$ds/keys.parquet')))")
  if [ ! -f $out/full_embeddings.npy ]; then
    EMB_FAMILY=jina nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_$kind $kind $out --merge "${dirs[@]}" --full-size $rows > $Q/logs/merge_${ds}_${kind}_$m.log 2>&1 \
      || { echo "merge FAIL $ds $kind $m"; continue; }
  fi
  rm -rf $E/scores/cpu_seed42/by_label/$lab/$ds.partial
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $SC $E/lists/cpu_seed42/$ds $out/full_embeddings.npy \
    $E/scores/cpu_seed42/by_label $lab --device cuda > $Q/logs/score_${ds}_$lab.log 2>&1 || { echo "score FAIL $ds $lab"; continue; }
  mkdir -p $E/scores/cpu_seed42/$ds
  ln -sfn ../by_label/$lab/$ds $E/scores/cpu_seed42/$ds/$lab
  echo "scored $ds $lab $(date -Is)"
done
