#!/usr/bin/env bash
# inline Dataset-1 Qwen: 5 remote GPU workers on queue.txt (pre-synced one host at a time), then finalize
set -uo pipefail
Q=/artifact/rell/workspace/exp_inline/qwen_clap; cd $Q
for hg in gpu1:0 gpu2:0 gpu2:1 pve1:0 pve2:0; do h=${hg%%:*}; g=${hg#*:}
  bash worker_inline.sh $h $g > logs/worker_${h}_$g.log 2>&1 &
  sleep 60   # stagger: the first rsync of a pool to a host must not race with a second worker on the same host
done
wait; echo "workers finished $(date -Is)"; bash finalize_inline.sh; echo "finalize finished $(date -Is)"
ls -d $Q/claims/FAILED_* 2>/dev/null && echo "SOME UNITS FAILED"
