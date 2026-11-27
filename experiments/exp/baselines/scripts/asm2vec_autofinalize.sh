#!/usr/bin/env bash
# S5: once all four asm2vec_finish.sh logs end with 'done', run asm2vec_autofinalize.py (cpu_seed42) once.
B=/artifact/rell/workspace/exp/baselines
for g in Oc_coreutils Oc_dataset1 original_coreutils original_dataset1; do
  until grep -q '^done' $B/logs/asm2vec_finish_$g.log 2>/dev/null; do sleep 300; done
done
/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python \
  $B/scripts/asm2vec_autofinalize.py > $B/logs/asm2vec_autofinalize.log 2>&1
