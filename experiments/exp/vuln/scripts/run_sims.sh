#!/usr/bin/env bash
# S12: sims.npz for every feature-vector / signature method that has its features (GMN and HermesSim/ReLL elsewhere).
set -uo pipefail
V=/artifact/rell/workspace/exp/vuln
PY=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
s() { [ -f $2/functions.csv ] && $PY $V/scripts/sims_vuln.py $1 $2 $V/scores/$3; }
for a in original Oc; do
  s vector $V/feat/$a/s2v_features $a/s2v
  s vector $V/feat/$a/asm2vec_features $a/asm2vec
  s fss $V/feat/$a/fss_features $a/fss
  s catalog1 $V/feat/$a/catalog1_features $a/catalog1
  s vector $V/emb/clap_$a $a/clap
  s vector $V/emb/dejina_$a $a/dejina
  s vector $V/emb/qwen_06b_asm_norm_$a $a/qwen_06b_asm
  s vector $V/emb/qwen_4b_asm_norm_$a $a/qwen_4b_asm
  s vector $V/emb/hermes_$a $a/hermes
done
s vector $V/emb/qwen_06b_oc_ir_canon Oc/qwen_06b_ir
s vector $V/emb/qwen_4b_oc_ir_canon Oc/qwen_4b_ir
s vector $V/emb/rell_Oc Oc/rell
echo sims done
