#!/usr/bin/env bash
set -uo pipefail
G=/artifact/rell/workspace/exp/ghidra_ir; R=/artifact/rell
mkdir -p $G/tmp
cd $R && TMPDIR=$G/tmp USE_TORCH=0 OMP_NUM_THREADS=1 $R/.venv/bin/python $G/code/irsim_text.py --bc-root $G/bc --list $G/list_bc.txt --out $G/text --workers 24 --tag cu
echo "irsim rc=$? $(date -Is)"
