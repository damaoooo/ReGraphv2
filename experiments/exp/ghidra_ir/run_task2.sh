#!/usr/bin/env bash
# Ghidra coreutils high .ll -> Oc .bc with the cluster's Scripts/cluster/task2_bc.py (unchanged copy in code/), local LLVM 18.1.3
set -uo pipefail
G=/artifact/rell/workspace/exp/ghidra_ir; R=/artifact/rell
cd $R && PYTHONPATH=$R/Scripts OMP_NUM_THREADS=1 $R/.venv/bin/python $G/code/task2_bc.py $G/ll $G/bc --opt-level Oc --list $G/list.txt --workers 24 --timeout 28800
echo "task2 rc=$? $(date -Is)"
