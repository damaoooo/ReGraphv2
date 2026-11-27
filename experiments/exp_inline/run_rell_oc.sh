#!/usr/bin/env bash
# inline ablation: retrain ReLL at Oc on Dataset-1-inline-Oc-fused with EXACTLY the main Oc run's settings
# (exp/rell/runs/oc/run.log: 15 config overrides; code = Pretrain unchanged since 422068a except a default path / dead test code).
# Logging: tensorboard only (no wandb upload); this does not affect training.
set -uo pipefail
export REPO_ROOT=/artifact/rell/workspace/exp_inline/rell_root
export PYTHON_CMD=/artifact/rell/.venv/bin/python WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0
cd $REPO_ROOT
bash Scripts/train/train_test_fused_opt.sh Oc --max-length 2048 --save-steps 5000 --eval-steps 5000 \
  --output-root $REPO_ROOT/runs/dataset1_inline_oc_fused \
  --train-set per_device_train_batch_size=8 --train-set gradient_checkpointing=false --train-set learning_rate=7.07e-5 \
  --train-set warmup_steps=500 --train-set moco_momentum=0.998 --train-set logging_steps=50 \
  --train-set report_to=tensorboard --train-set dataloader_num_workers=16
echo "EXIT $? $(date -Is)"
