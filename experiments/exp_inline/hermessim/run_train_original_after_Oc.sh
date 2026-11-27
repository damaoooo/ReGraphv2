#!/usr/bin/env bash
# inline HermesSim original: the 5090 cannot hold both models (~20 GB each), so train it after the Oc run finishes
H=/artifact/rell/workspace/exp_inline/hermessim; PY=/artifact/HermesSim-cluster/.venv/bin/python
until [ -f $H/outputs/e00_major_inline_Oc_sog/EXIT_CODE ]; do sleep 60; done
bash $H/train_hermes.sh original $H $PY 0 0-7 $H/outputs/e00_major_inline_Oc_sog/EXIT_CODE
echo "original finished $(date -Is) exit $(cat $H/outputs/e00_major_inline_original_sog/EXIT_CODE)"
