#!/usr/bin/env bash
# S3 step 1b: Talos selections (training / validation / testing) with rell/protocol.py, seed 11 (as 10-26),
# baseline venv (the pandas/numpy the protocol was run with), one process per variant.
set -uo pipefail
C=/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell
PY=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
T=/artifact/rell/workspace/exp/talos
cd $C
for v in original Oc; do
  nice $PY -m rell.protocol --flowchart $T/$v/flowchart_Dataset-1.csv --output $T/$v/protocol --seed 11 > $T/$v/protocol.log 2>&1 &
done
wait
tail -3 $T/original/protocol.log $T/Oc/protocol.log
