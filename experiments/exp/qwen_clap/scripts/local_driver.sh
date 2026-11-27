#!/usr/bin/env bash
# S7 local 5090: after the coreutils chain finishes, join the Dataset-1 queue as a worker; a finalize loop merges
# and scores finished pools every 10 minutes until all four Dataset-1 pools/models are scored.
Q=/artifact/rell/workspace/exp/qwen_clap
S=$Q/scripts
until grep -q 'chain_local_cu finished' $Q/logs/chain_local_cu.log 2>/dev/null; do sleep 60; done
( while true; do bash $S/finalize.sh >> $Q/logs/finalize.log 2>&1
    n=$(ls -d /artifact/rell/workspace/exp/scores/cpu_seed42/by_label/qwen3emb*_*/dataset1 2>/dev/null | wc -l)
    [ "$n" -ge 4 ] && break; sleep 600; done; echo "finalize loop done $(date -Is)" >> $Q/logs/finalize.log ) &
bash $S/worker.sh local 0 >> $Q/logs/worker_local.log 2>&1
wait
