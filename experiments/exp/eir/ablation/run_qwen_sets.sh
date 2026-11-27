#!/usr/bin/env bash
# S11: build the four new Qwen text pools for the coreutils ablation (4 workers, nice).
A=/artifact/rell/workspace/exp/eir/ablation
PY=/artifact/rell/.venv/bin/python
for k in oc_re_asm_norm eir_re_asm_norm eir_ir_canon o0_ir_canon; do
  nice $PY $A/eir_qwen_sets.py $k --workers 4 > $A/qwen_set_$k.log 2>&1; echo "$k exit $?"
done
