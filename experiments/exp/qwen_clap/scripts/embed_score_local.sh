#!/usr/bin/env bash
# S7: Qwen3-Embedding zero-shot on one text pool on the local 5090, then score on cpu_seed42 with the same
# score_candidates.py (sha256 1866e945...) as ReLL / HermesSim. Settings as 10-31 / 11-02 (embed_qwen.py unchanged):
# max_length 2048, token budget 65536 (0.6B) / 32768 (4B), flash_attention_2, bf16, last-token pooling, L2 norm.
# usage: embed_score_local.sh <dataset> <kind asm_norm|oc_ir_canon> <06b|4b> [shard shards]
set -uo pipefail
ds=$1 kind=$2 m=$3 shard=${4:-0} shards=${5:-1}
E=/artifact/rell/workspace/exp
Q=$E/qwen_clap
PY=/artifact/rell/.venv/bin/python
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_qwen.py
SC=/artifact/rell/Scripts/scoring/score_candidates.py
if [ "$m" = 4b ]; then MODEL=/artifact/rell/workspace/models/Qwen3-Embedding-4B; B=32768; P=qwen3emb4b
else MODEL=Qwen/Qwen3-Embedding-0.6B; B=65536; P=qwen3emb06b; fi
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$ds/keys.parquet')))")
name=${ds}_${kind}_${m}
[ "$shards" -gt 1 ] && name=${name}_u${shard}of${shards}
out=$Q/emb/$name
full=""; [ "$shards" -eq 1 ] && full="--full-size $n"
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_${kind} $kind $out \
  --model $MODEL --token-budget $B --shard $shard --shards $shards $full > $Q/logs/embed_$name.log 2>&1 || { echo "embed FAIL $name"; exit 1; }
[ "$shards" -gt 1 ] && { echo "embedded shard $name"; exit 0; }
lab=${P}_${kind}
rm -rf $E/scores/cpu_seed42/by_label/$lab/$ds.partial
CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY $SC $E/lists/cpu_seed42/$ds $out/full_embeddings.npy \
  $E/scores/cpu_seed42/by_label $lab --device cuda > $Q/logs/score_${ds}_$lab.log 2>&1 || { echo "score FAIL $name"; exit 1; }
mkdir -p $E/scores/cpu_seed42/$ds
ln -sfn ../by_label/$lab/$ds $E/scores/cpu_seed42/$ds/$lab
echo "done $name"
