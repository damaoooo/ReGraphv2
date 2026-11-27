#!/usr/bin/env bash
# S15 (2026-11-09): copy of worker_8b.sh for CodeXEmbed (400M, 2B) and Jina code embeddings (0.5B, 1.5B) via embed_family.py.
# Model at the same path on every host (/home/user/r2qwen/models/Qwen3-Embedding-8B; locally a symlink to
# workspace/models), token budget 16384 (fits 24 GB 4090s). Queue queue_fam.txt, claims claims_fam. Original header:
# S7 work queue worker (runs on the workstation, drives one GPU). Items are lines of queue.txt:
#   <dataset> <kind> <06b|4b> <shard> <shards>
# A worker claims an item with an atomic mkdir under claims/, embeds it (local or over ssh), copies the shard back to
# emb/<name>/ and writes emb/<name>/DONE. finalize.sh merges + scores when all shards of a pool/model are DONE.
# Remote hosts get the pool, embed_qwen.py and lora.py once per pool (this worker is the only one syncing to its host).
# usage: worker.sh <host local|gpu2|pve1|pve2|gpu1> <gpu index>
set -uo pipefail
host=$1 gpu=$2
Q=/artifact/rell/workspace/exp/qwen_clap
EMB=/artifact/rell/workspace/exp/code/qwen_eval/embed_family.py
MD=/home/user/r2qwen/models  # same path on all hosts (local: symlinks)
PY=/artifact/rell/.venv/bin/python
R=/home/user/r2qwen
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
SSHO=(-o BatchMode=yes)
[ -n "${IP[$host]:-}" ] && SSHO+=(-o "HostName=${IP[$host]}" -o "HostKeyAlias=$host.example.org")
RSH="ssh ${SSHO[*]}"
mkdir -p $Q/claims_fam $Q/emb $Q/logs
while true; do
  item=""
  while read -r ds kind m s n; do
    [ -z "$ds" ] && continue
    name=${ds}_${kind}_${m}_u${s}of${n}
    if mkdir $Q/claims_fam/$name 2>/dev/null; then item="$ds $kind $m $s $n"; echo "$host:$gpu $(date -Is)" > $Q/claims_fam/$name/by; break; fi
  done < $Q/queue_fam.txt
  [ -z "$item" ] && { echo "$host:$gpu queue empty $(date -Is)"; exit 0; }
  read -r ds kind m s n <<< "$item"
  name=${ds}_${kind}_${m}_u${s}of${n}
  case $m in
    jina05b) FAM=jina; MODEL=$MD/jina-code-embeddings-0.5b; B=65536;;
    jina15b) FAM=jina; MODEL=$MD/jina-code-embeddings-1.5b; B=32768;;
    codex400m) FAM=codex400m; MODEL=$MD/SFR-Embedding-Code-400M_R; B=65536;;
    codex2b) FAM=codex2b; MODEL=$MD/SFR-Embedding-Code-2B_R; B=24576;;
    codex2bs) FAM=codex2b; MODEL=$MD/SFR-Embedding-Code-2B_R; B=1;;  # 2026-11-10: one sequence per batch (sdpa in the remote code is padding-sensitive)
    *) echo "unexpected model $m"; exit 1;;
  esac
  args="--model $MODEL --token-budget $B --shard $s --shards $n"
  log=$Q/logs/embed_$name.log
  echo "$host:$gpu start $name $(date -Is)"
  if [ "$host" = local ]; then
    HF_HUB_OFFLINE=1 EMB_FAMILY=$FAM CUDA_VISIBLE_DEVICES=$gpu nice taskset -c 0-7 $PY $EMB $Q/pools/${ds}_$kind $kind $Q/emb/$name $args > $log 2>&1
    rc=$?
  else
    ssh "${SSHO[@]}" $host "mkdir -p $R/pools $R/emb" && \
    rsync -a -e "$RSH" $EMB ${EMB%/*}/embed_qwen.py ${EMB%/*}/lora.py $host:$R/ && \
    rsync -a -e "$RSH" $Q/pools/${ds}_$kind $host:$R/pools/ && \
    ssh "${SSHO[@]}" $host "cd /artifact/rell && HF_HUB_OFFLINE=1 EMB_FAMILY=$FAM CUDA_VISIBLE_DEVICES=$gpu nice $PY $R/embed_family.py $R/pools/${ds}_$kind $kind $R/emb/$name $args" > $log 2>&1 && \
    mkdir -p $Q/emb/$name && rsync -a -e "$RSH" $host:$R/emb/$name/ $Q/emb/$name/
    rc=$?
  fi
  if [ $rc -eq 0 ] && [ -f $Q/emb/$name/meta.json ]; then touch $Q/emb/$name/DONE; echo "$host:$gpu done $name $(date -Is)"
  else echo "$host:$gpu FAIL $name rc=$rc $(date -Is)"; mv $Q/claims_fam/$name $Q/claims_fam/FAILED_${name}_$(date +%s); exit 1; fi
done
