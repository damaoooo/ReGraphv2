#!/usr/bin/env bash
# plan S0 preflight: train 200 steps of ReLL Oc on the fused data with the modernBERT-gnn code (worktree
# r2-train @422068a), same hyperparameters as the real run, to prove the Cluster-produced format loads and trains.
# usage: preflight_rell.sh [gpu]
set -euo pipefail
gpu=${1:-0}
R=/artifact/rell
out=/artifact/rell/workspace/exp/preflight/rell_oc_200steps
mkdir -p "$out"
cd "$R"
export REPO_ROOT=$R PYTHON_CMD=/artifact/rell/.venv/bin/python WANDB_MODE=disabled
CUDA_VISIBLE_DEVICES=$gpu bash Scripts/train/train_test_fused_opt.sh Oc --output-root "$out" \
  --steps 200 --save-steps 200 --eval-steps 200 --eval-samples 2000 --pool-samples 10000 \
  --train-set per_device_train_batch_size=8 --train-set gradient_checkpointing=false \
  --train-set learning_rate=7.07e-5 --train-set warmup_steps=500 \
  --train-set moco_momentum=0.998 --train-set logging_steps=50
echo $? > "$out/EXIT_CODE"
