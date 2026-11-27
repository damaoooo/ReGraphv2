#!/usr/bin/env bash
# S11: train + evaluate ReLL on EIR. Same commands as Scripts/train/train_test_fused_opt.sh (r2-train @422068a) and the
# same hyper-parameters as the runs (scripts/train_level.sh): batch 8, lr 7.07e-5, warmup 500, MoCo momentum 0.998,
# 1 epoch, length 2048, seed 42 (config default), save/eval every 5000 steps. Only the data directories differ: the
# opt-level wrapper only accepts O0..Oc, so the two python commands are called directly.
# usage: train_eir.sh <eir_fused_root with {train,validation,test}_final_set> <out_dir> <gpu> <workers> [online|offline]
set -uo pipefail
D=$1 out=$2 gpu=$3 workers=$4 mode=${5:-online}
R=/artifact/rell
PY=/artifact/rell/.venv/bin/python
mkdir -p "$out"; hostname > "$out/HOST"; date -Is > "$out/STARTED"
cd "$R" || exit 1
export WANDB_MODE=$mode WANDB_ENTITY=anonymous WANDB_PROJECT=rell-dataset1 WANDB_RUN_GROUP=rell-bs8 \
       WANDB_NAME=dataset1-EIR-bs8 WANDB_TAGS=EIR,bs8,cfg_ddg,$(hostname) WANDB_DIR=$out CUDA_VISIBLE_DEVICES=$gpu
nice -n 5 $PY -m Pretrain.run_pretrain train \
  --dataset-dir "$D/train_final_set" --validation-dataset-dir "$D/validation_final_set" \
  --set max_seq_length=2048 --set save_steps=5000 --set eval_steps=5000 \
  --set output_dir="$out/checkpoints_cfg_ddg" --set logging_dir="$out/tensorboard_cfg_ddg" --set final_model_dir="$out/model" \
  --set per_device_train_batch_size=8 --set gradient_checkpointing=false --set learning_rate=7.07e-5 \
  --set warmup_steps=500 --set moco_momentum=0.998 --set logging_steps=50 --set report_to=all \
  --set dataloader_num_workers=$workers > "$out/train.log" 2>&1
rc=$?; echo $rc > "$out/TRAIN_EXIT"
[ $rc -eq 0 ] || exit $rc
# test embeddings for every test_final_set that exists (Dataset-1 only if its EIR test set was built)
for t in "$D/test_final_set" ${EXTRA_TEST:-}; do
  [ -d "$t/train_dataset_pool" ] || continue
  tag=$(basename "$(dirname "$t")")
  nice -n 5 $PY evaluation.py "$t/train_positive_map.pkl" --dataset-path "$t/train_dataset_pool" \
    --model-path "$out/model_cfg_ddg" --max-length 2048 --batch-size 16 --gpu-batch-size 256 \
    --eval-samples 0 --pool-samples 0 --embeddings-path "$out/test_embeddings_$tag.npy" \
    --markdown-output "$out/test_results_$tag.md" --cfg --ddg --bf16 > "$out/test_eval_$tag.log" 2>&1
  echo "$tag $?" >> "$out/EVAL_EXIT"
done
date -Is > "$out/FINISHED"
