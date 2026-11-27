#!/usr/bin/env bash
# inline HermesSim: both inputs on the local 5090 at once (original cpus 0-7, Oc 8-15), after the ReLL scoring chain
H=/artifact/rell/workspace/exp_inline/hermessim; PY=/artifact/HermesSim-cluster/.venv/bin/python
until grep -q "ALL DONE" /artifact/rell/workspace/exp_inline/rell/run_rell_scoring.log 2>/dev/null; do sleep 60; done
touch $H/GPU_FREE
bash $H/train_hermes.sh original $H $PY 0 0-7 $H/GPU_FREE &
bash $H/train_hermes.sh Oc $H $PY 0 8-15 $H/GPU_FREE &
wait; echo "both finished $(date -Is)"; cat $H/outputs/*/EXIT_CODE
