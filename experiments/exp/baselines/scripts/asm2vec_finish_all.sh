#!/usr/bin/env bash
# S5: start asm2vec_finish.sh (list cpu_seed42) for the input x dataset groups not yet scored (each waits for its
# own pve inference), then asm2vec_autofinalize.sh. coreutils Oc was already scored (its log ends with 'done').
S=/artifact/rell/workspace/exp/baselines/scripts/asm2vec_finish.sh
L=/artifact/rell/workspace/exp/baselines/logs
for g in "Oc coreutils" "Oc dataset1" "original coreutils" "original dataset1"; do
  set -- $g
  grep -q '^done' $L/asm2vec_finish_$1_$2.log 2>/dev/null || bash $S $1 $2 &
done
wait
bash /artifact/rell/workspace/exp/baselines/scripts/asm2vec_autofinalize.sh
