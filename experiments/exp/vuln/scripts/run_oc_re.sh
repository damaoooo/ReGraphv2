#!/usr/bin/env bash
# task2 Oc (.ll -> .bc) and task4 (.bc -> .re) for the vuln lifts, scripts at 7d880f8 (Scripts/cluster).
# usage: run_oc_re.sh LIST   (.ll paths relative to lift/, one per line)
set -euo pipefail
V=/artifact/rell/workspace/exp/vuln
C=$V/code/regraph
PY=/home/user/miniconda3/envs/ReLL/bin/python
LIST=$(realpath "$1")
cd $V
$PY $C/Scripts/cluster/task2_bc.py lift bc_Oc --opt-level Oc --workers 6 --list "$LIST"
$PY $C/Scripts/cluster/task4_re.py bc_Oc re_Oc --list "$LIST" --workers 6
