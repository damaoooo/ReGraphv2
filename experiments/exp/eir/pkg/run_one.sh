#!/usr/bin/env bash
# EIR pilot: lift one binary with rev.ng (isolate artifact = one LLVM function per function, CPU state in CSV
# globals, no LLVM optimization). usage: run_one.sh <binary> <outname>
set -uo pipefail
cd /artifact/rell/workspace/exp/eir/pilot
b=$1 n=$2
s=$(date +%s)
/usr/bin/time -v nice -n 10 /home/user/tools/revng/revng quick artifact isolate --analyses "${ANALYSES:-parse-binary,detect-abi}" "$b" -o "$n.isolate.tar" --tar > "$n.log" 2>&1
rc=$?
echo "$n rc=$rc wall=$(( $(date +%s) - s ))s $(grep -m1 'Maximum resident' "$n.log" | awk '{print $6/1024 " MB"}')"
