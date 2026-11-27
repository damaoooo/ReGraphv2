#!/usr/bin/env bash
# S13 (2026-11-07): Qwen3-Embedding 0.6B / 4B zero-shot on the Oc .re asm pools of both test pools, on 6 GPUs
# (local 5090, gpu1, gpu2 x2, pve1, pve2), then merge + score on cpu_seed42 (finalize_ocre.sh, scorer unchanged).
set -uo pipefail
Q=/artifact/rell/workspace/exp/qwen_clap
cd $Q
for hg in local:0 gpu1:0 gpu2:1 pve1:0 pve2:0 gpu2:0; do
  h=${hg%%:*}; g=${hg#*:}
  bash scripts/worker_ocre.sh $h $g > logs/worker_ocre_${h}_$g.log 2>&1 &
  sleep 20
done
wait
echo "workers finished $(date -Is)"
bash scripts/finalize_ocre.sh
echo "finalize finished $(date -Is)"
ls -d $Q/claims_ocre/FAILED_* 2>/dev/null && echo "SOME UNITS FAILED"
