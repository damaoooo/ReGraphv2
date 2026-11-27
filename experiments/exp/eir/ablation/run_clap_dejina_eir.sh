#!/usr/bin/env bash
# S11 ablation: CLAP and DEJINA embeddings of the EIR .re tier on the local 5090, with clap_dejina/embed.py unchanged
# (same settings as S7 / DEJINA r2b), merged to the coreutils keys size. Inputs: eir-re/{clap-export,dejina-pseudo}/EIR.
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
CD=/artifact/rell/workspace/exp/code/clap_dejina
PY=/artifact/rell/.venv/bin/python
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/coreutils/keys.parquet')))")
mkdir -p $A/emb $A/logs
cd $CD
for m in clap dejina; do
  src=/artifact/rell/workspace/data/eir-re/clap-export/EIR; [ $m = dejina ] && src=/artifact/rell/workspace/data/eir-re/dejina-pseudo/EIR
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed $m $src $A/emb/${m}_coreutils_EIR > $A/logs/embed_${m}_EIR.log 2>&1 \
    && $PY embed.py merge $A/emb/${m}_coreutils_EIR_pool $A/emb/${m}_coreutils_EIR --full-size $n >> $A/logs/embed_${m}_EIR.log 2>&1
  echo "$m exit $?"
done
