#!/usr/bin/env bash
# S12 CLAP asm + DEJINA pseudocode exports (exporters, unchanged) for both arms: original first (writes the keep
# lists), then Oc with the original's kept names. Databases: ida/<arm>/idbs/vuln.tar.zst (make_ida_plans.py).
set -euo pipefail
V=/artifact/rell/workspace/exp/vuln
PY=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
export IDADIR=/home/user/ida-pro-9.4 PYTHONPATH=/home/user/ida-pro-9.4/idalib/python IDAUSR=$V/idausr
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 TMPDIR=$V/ida/tmp
mkdir -p $TMPDIR
W=${WORKERS:-3}
for arm in original Oc; do
  nice $PY /artifact/rell/workspace/exp/qwen_clap/clap_pkg/clap_export.py run $arm $V/ida/$arm/plan.json \
    $V/ida/$arm/idbs $V/ida/clap --workers $W >> $V/logs/clap_export.log 2>&1
done
for arm in original Oc; do
  nice $PY /artifact/rell/workspace/exp/dejina/dejina_pkg/dejina_export.py run $arm $V/ida/$arm/plan.json \
    $V/ida/$arm/idbs $V/ida/dejina --workers $W --keep-dir $V/ida/clap/keep >> $V/logs/dejina_export.log 2>&1
done
echo exports done
