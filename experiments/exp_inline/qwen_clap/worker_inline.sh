#!/usr/bin/env bash
# inline ablation worker (copy of worker_ghidra.sh): exp_inline/qwen_clap queue.txt / claims, remote dir ~/r2qwen_inline
# instruction, as eir/ablation did). Queue queue.txt, claims claims. Original worker header follows.
# S7 work queue worker (runs on the workstation, drives one GPU). Items are lines of queue.txt:
#   <dataset> <kind> <06b|4b> <shard> <shards>
# A worker claims an item with an atomic mkdir under claims/, embeds it (local or over ssh), copies the shard back to
# emb/<name>/ and writes emb/<name>/DONE. finalize.sh merges + scores when all shards of a pool/model are DONE.
# Remote hosts get the pool, embed_qwen.py and lora.py once per pool (this worker is the only one syncing to its host).
# usage: worker.sh <host local|gpu2|pve1|pve2|gpu1> <gpu index>
set -uo pipefail
host=$1 gpu=$2
Q=/artifact/rell/workspace/exp_inline/qwen_clap
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_qwen.py
M4=/artifact/rell/workspace/models/Qwen3-Embedding-4B
M4R=/home/user/Dataset-1-ReLL/qwen_native_vs_oc/models/Qwen3-Embedding-4B  # remote copy, same sha256
PY=/artifact/rell/.venv/bin/python
R=/home/user/r2qwen_inline  # inline: own remote dir (pool names equal the main ones)
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
SSHO=(-o BatchMode=yes)
[ -n "${IP[$host]:-}" ] && SSHO+=(-o "HostName=${IP[$host]}" -o "HostKeyAlias=$host.example.org")
RSH="ssh ${SSHO[*]}"
mkdir -p $Q/claims $Q/emb $Q/logs
while true; do
  item=""
  while read -r ds kind m s n; do
    [ -z "$ds" ] && continue
    name=${ds}_${kind}_${m}_u${s}of${n}
    if mkdir $Q/claims/$name 2>/dev/null; then item="$ds $kind $m $s $n"; echo "$host:$gpu $(date -Is)" > $Q/claims/$name/by; break; fi
  done < $Q/queue.txt
  [ -z "$item" ] && { echo "$host:$gpu queue empty $(date -Is)"; exit 0; }
  read -r ds kind m s n <<< "$item"
  name=${ds}_${kind}_${m}_u${s}of${n}
  if [ "$m" = 4b ]; then MODEL=$M4; [ "$host" = local ] || MODEL=$M4R; B=32768; else MODEL=Qwen/Qwen3-Embedding-0.6B; B=65536; fi
  ekind=$kind  # instruction = the pool kind (asm_norm or oc_ir_canon), as S7
  args="--model $MODEL --token-budget $B --shard $s --shards $n"
  log=$Q/logs/embed_$name.log
  echo "$host:$gpu start $name $(date -Is)"
  if [ "$host" = local ]; then
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_$kind $ekind $Q/emb/$name $args > $log 2>&1
    rc=$?
  else
    ssh "${SSHO[@]}" $host "mkdir -p $R/pools $R/emb" && \
    rsync -a -e "$RSH" $EMB ${EMB%/*}/lora.py $host:$R/ && \
    rsync -a -e "$RSH" $Q/pools/${ds}_$kind $host:$R/pools/ && \
    ssh "${SSHO[@]}" $host "cd /artifact/rell && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu nice $PY $R/embed_qwen.py $R/pools/${ds}_$kind $ekind $R/emb/$name $args" > $log 2>&1 && \
    mkdir -p $Q/emb/$name && rsync -a -e "$RSH" $host:$R/emb/$name/ $Q/emb/$name/
    rc=$?
  fi
  if [ $rc -eq 0 ] && [ -f $Q/emb/$name/meta.json ]; then touch $Q/emb/$name/DONE; echo "$host:$gpu done $name $(date -Is)"
  else echo "$host:$gpu FAIL $name rc=$rc $(date -Is)"; mv $Q/claims/$name $Q/claims/FAILED_${name}_$(date +%s); exit 1; fi
done
