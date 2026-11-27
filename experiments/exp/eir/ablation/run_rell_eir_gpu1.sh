#!/usr/bin/env bash
# S11 B: ReLL inference (trained O0 / Oc models, test only) on the EIR body-first ablation subset on gpu1 GPU0, with the
# same infer_subset.py / repo copy as the coreutils ReLL embeddings (rell/run_cu_remote.sh). Also embeds the 256-row
# Oc check subset with the Oc model. Results copied back to eir/ablation/rell_eir/.
set -euo pipefail
A=/artifact/rell/workspace/exp/eir/ablation
E=/artifact/rell/workspace/exp/rell
W=/home/user/r2eval_eir
h=gpu1
ssh -o BatchMode=yes $h "mkdir -p $W"
rsync -a $A/rell_eir/eir/ $h:$W/eir/
rsync -a $A/rell_eir/oc_check/ $h:$W/oc_check/
rsync -a $E/infer_subset.py $h:$W/
rsync -a $E/models/O0/ $h:$W/model_O0/
rsync -a /artifact/rell/workspace/exp/rell/runs/oc/model_cfg_ddg/ $h:$W/model_Oc/
for job in "O0 eir" "Oc eir" "Oc oc_check"; do
  set -- $job; m=$1 d=$2
  ssh -o BatchMode=yes $h "cd $W && CUDA_VISIBLE_DEVICES=0 nice -n 10 taskset -c 0-7 /artifact/rell/.venv/bin/python infer_subset.py /artifact/rell-r2train $W/$d $W/model_$m $W/${d}_$m.npy 8 > $W/${d}_$m.log 2>&1; echo $m $d rc=\$?"
done
rsync -a "$h:$W/*.npy" "$h:$W/*.json" "$h:$W/*.log" $A/rell_eir/
ls -la $A/rell_eir/
