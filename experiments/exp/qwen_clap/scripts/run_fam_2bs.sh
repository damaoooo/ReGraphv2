#!/usr/bin/env bash
# S15b (2026-11-10): rerun CodeXEmbed 2B with one sequence per batch (codex2bs), then finalize.
# 6 GPUs, then merge + score on cpu_seed42 (finalize_fam.sh, scorer unchanged). Start detached (ppid 1), not from a Claude shell.
set -uo pipefail
Q=/artifact/rell/workspace/exp/qwen_clap
W=/artifact/rell/workspace/models
cd $Q
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
for hg in local:0 gpu1:0 gpu2:1 pve1:0 pve2:0 gpu2:0; do
  h=${hg%%:*}; g=${hg#*:}
  bash scripts/worker_fam.sh $h $g > logs/worker_fam2bs_${h}_$g.log 2>&1 &
  sleep 20
done
wait
echo "workers finished $(date -Is)"
bash scripts/finalize_fam.sh
echo "finalize finished $(date -Is)"
ls -d $Q/claims_fam/FAILED_* 2>/dev/null && echo "SOME UNITS FAILED"
