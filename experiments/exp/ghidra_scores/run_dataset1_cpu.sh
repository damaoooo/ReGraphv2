#!/usr/bin/env bash
# dataset1 CPU part: GOc only finishes its Pool10000 scoring (features/signatures already built; rebuilding them would
# change the signature hashes of the completed tasks); GMG GO0 GO3 run the full relevel_sig in parallel
cd /artifact/rell/workspace/exp/ghidra_scores
B=/artifact/rell/workspace/exp/baselines
(bash $B/scripts/sig_p10000.sh dataset1 GOc > logs/dataset1_GOc_sig_resume.log 2>&1; echo "GOc sig rc=$? $(date -Is)") &
for V in GMG GO0 GO3; do
  (bash $B/scripts/relevel_sig.sh dataset1 $V > logs/dataset1_${V}_sig.log 2>&1; echo "$V sig rc=$? $(date -Is)") &
done
wait; echo "CPU ALL DONE $(date -Is)"
