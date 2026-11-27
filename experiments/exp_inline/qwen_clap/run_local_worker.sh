#!/usr/bin/env bash
# join the inline Qwen queue with the local 5090 once the ReLL scoring chain has released it
Q=/artifact/rell/workspace/exp_inline/qwen_clap
until grep -q "ALL DONE" /artifact/rell/workspace/exp_inline/rell/run_rell_scoring.log 2>/dev/null; do sleep 120; done
cd $Q && bash worker_inline.sh local 0 > logs/worker_local_0.log 2>&1
echo "local worker finished $(date -Is)"
