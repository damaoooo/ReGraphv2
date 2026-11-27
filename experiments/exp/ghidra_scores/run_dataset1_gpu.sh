#!/usr/bin/env bash
# dataset1 GPU part: CLAP + Qwen 0.6B per tier, one after another on GPU 0
cd /artifact/rell/workspace/exp/ghidra_scores
for V in GOc GMG GO0 GO3; do bash score_ghidra_gpu.sh dataset1 $V > logs/dataset1_${V}_gpu.log 2>&1; echo "$V gpu rc=$? $(date -Is)"; done
echo "GPU ALL DONE $(date -Is)"
