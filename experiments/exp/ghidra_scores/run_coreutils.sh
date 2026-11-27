#!/usr/bin/env bash
# coreutils: the 4 Ghidra tiers one after another (GPU steps share GPU 0)
cd /artifact/rell/workspace/exp/ghidra_scores
for V in GOc GMG GO0 GO3; do bash score_ghidra.sh coreutils $V > logs/coreutils_$V.log 2>&1; echo "$V rc=$? $(date -Is)"; done
echo "ALL TIERS DONE $(date -Is)"
