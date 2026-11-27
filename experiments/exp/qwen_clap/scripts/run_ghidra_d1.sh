#!/usr/bin/env bash
# 2026-11-13: Dataset-1 Ghidra tiers. Remote GPUs embed Qwen 0.6B shards from queue_ghidra.txt right away; the local
# 5090 first runs CLAP for GMG GO0 GO3 (GOc CLAP is done), then joins the queue; finalize merges + scores.
set -uo pipefail
Q=/artifact/rell/workspace/exp/qwen_clap; E=${Q%/qwen_clap}
cd $Q
for hg in gpu1:0 gpu2:0 gpu2:1 pve1:0 pve2:0; do
  h=${hg%%:*}; g=${hg#*:}
  bash scripts/worker_ghidra.sh $h $g > logs/worker_ghidra_${h}_$g.log 2>&1 &
  sleep 20
done
( for V in GMG GO0 GO3; do bash $E/relevel/clap_relevel.sh dataset1 $V > $E/ghidra_scores/logs/dataset1_${V}_clap.log 2>&1; echo "clap $V rc=$? $(date -Is)"; done
  bash scripts/worker_ghidra.sh local 0 > logs/worker_ghidra_local_0.log 2>&1 ) &
wait
echo "workers finished $(date -Is)"
bash scripts/finalize_ghidra.sh
echo "finalize finished $(date -Is)"
ls -d $Q/claims_ghidra/FAILED_* 2>/dev/null && echo "SOME UNITS FAILED"
