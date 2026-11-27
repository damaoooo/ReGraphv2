#!/usr/bin/env bash
# lift one test-pool build with the MMAT_GENERATED translator (Scripts/ida2llvm_generated.py), pool functions only.
# usage: lift_one.sh <dataset> <bin>     e.g. lift_one.sh coreutils coreutils/x64-gcc-14-O0_sort
set -uo pipefail
ds=$1 bin=$2
W=/artifact/rell/workspace
case $ds in coreutils) src=$W/data/binaries/coreutils/orig/$bin ;; dataset1) src=$W/data/binaries/dataset1/orig/$bin ;; esac
work=$W/build/mgen/idb/$ds/$bin; out=$W/data/mgen/$ds/ll/$bin.ll
[ -f "$out" ] && grep -q '"status": "ok"' "$out.lift.json" 2>/dev/null && exit 0
mkdir -p "$(dirname "$work")" "$(dirname "$out")"
[ -f "$work" ] || cp "$src" "$work"
IDAUSR=$W/exp/cluster_request/localtest/idausr_clean IDADIR=$HOME/ida-pro-9.4 PYTHONPATH=$HOME/ida-pro-9.4/idalib/python \
  timeout ${LIFT_TIMEOUT:-14400} /artifact/rell/.venv/bin/python -W ignore \
  /artifact/rell/Scripts/ida2llvm_generated.py -f "$work" -o "$out" --functions $W/exp/mgen/fvas/$ds/$bin.txt \
  > "$out.stdout" 2>&1
echo "$(date -Is) $ds $bin rc=$? $(tail -1 "$out.stdout" | cut -c1-200)"
