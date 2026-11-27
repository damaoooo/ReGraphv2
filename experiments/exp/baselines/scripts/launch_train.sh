#!/usr/bin/env bash
# S5: ship one input's training data (train/val acfg_disasm in author layout + its Talos protocol) to its pve host
# under /data/rell-baselines/<variant>, then start train_pve.sh there detached. original -> pve1, Oc -> pve2.
# usage: launch_train.sh <original|Oc>
set -euo pipefail
V=$1; H=pve1; [ "$V" = Oc ] && H=pve2
C=/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell
python3 /artifact/rell/workspace/exp/baselines/scripts/fix_complete.py $V
ssh -o BatchMode=yes $H "mkdir -p /data/rell-baselines/$V/features /data/rell-baselines/$V/protocol; df -h /data | tail -1"
rsync -a $C/runs/$V/features/training $C/runs/$V/features/validation $H:/data/rell-baselines/$V/features/
rsync -a --exclude=features /artifact/rell/workspace/exp/talos/$V/protocol/ $H:/data/rell-baselines/$V/protocol/
rsync -a /artifact/rell/workspace/exp/baselines/scripts/train_pve.sh $H:/data/rell-baselines/
ssh -o BatchMode=yes $H "du -sh /data/rell-baselines/$V; setsid nohup bash /data/rell-baselines/train_pve.sh $V > /dev/null 2>&1 < /dev/null & sleep 1; echo launched $V on $H"
