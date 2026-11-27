#!/usr/bin/env bash
# dataset1: the 4 Ghidra tiers, after the coreutils run has finished
cd /artifact/rell/workspace/exp/ghidra_scores
until grep -q "ALL TIERS DONE" logs/run_coreutils.log 2>/dev/null; do sleep 60; done
for V in GOc GMG GO0 GO3; do bash score_ghidra.sh dataset1 $V > logs/dataset1_$V.log 2>&1; echo "$V rc=$? $(date -Is)"; done
echo "ALL TIERS DONE $(date -Is)"
