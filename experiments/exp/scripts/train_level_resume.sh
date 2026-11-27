#!/usr/bin/env bash
# plan S1: train + evaluate one ReLL level with the exact hyperparameters of the 10-25 run (d1_queue.sh):
# batch 8, lr 7.07e-5, warmup 500, MoCo momentum 0.998, 1 epoch, length 2048, seed 42 (config default).
# Only the dataloader worker count is set per host (does not change results) to keep shared CPUs free.
# Resume variant (adds --resume; continues from the latest checkpoint in runs/...). usage: train_level_resume.sh <repo_root> <level> <gpu> <workers> <wandb_mode>
set -uo pipefail
R=$1 L=$2 gpu=$3 workers=$4 mode=$5
cd "$R" || exit 1
out=$R/runs/dataset1_r2_${L,,}_fused
mkdir -p "$out"; [ -f "$out/EXIT_CODE" ] && mv "$out/EXIT_CODE" "$out/EXIT_CODE.before_resume"; date -Is > "$out/RESUMED"
export REPO_ROOT=$R PYTHON_CMD=${PYTHON_CMD:-/artifact/rell/.venv/bin/python}
export PATH=$HOME/.local/bin:/usr/lib/wsl/lib:$PATH
WANDB_MODE=$mode WANDB_ENTITY=anonymous WANDB_PROJECT=rell-dataset1 WANDB_RUN_GROUP=rell-bs8 \
WANDB_NAME=dataset1-${L}-bs8 WANDB_TAGS=${L},bs8,cfg_ddg,$(hostname) WANDB_DIR=$out \
CUDA_VISIBLE_DEVICES=$gpu nice -n 5 bash Scripts/train/train_test_fused_opt.sh "$L" --output-root "$out" \
  --save-steps 5000 --eval-steps 5000 \
  --train-set per_device_train_batch_size=8 --train-set gradient_checkpointing=false \
  --train-set learning_rate=7.07e-5 --train-set warmup_steps=500 \
  --train-set moco_momentum=0.998 --train-set logging_steps=50 --train-set report_to=all \
  --train-set dataloader_num_workers=$workers --resume > "$out/run_resume.log" 2>&1
echo $? > "$out/EXIT_CODE"; date -Is > "$out/FINISHED"
