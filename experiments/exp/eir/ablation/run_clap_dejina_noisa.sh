#!/usr/bin/env bash
# S11 v2: CLAP and DEJINA embeddings of the EIR .re tier with the rev.ng ISA / pc tags replaced by PC (strip_isa.py),
# same embed.py and settings as run_clap_dejina_eir.sh, then scoring as labels clap_EIR_noisa / dejina_EIR_noisa on
# cpu_seed42_eir (score_candidates.py unchanged). The tagged EIR scores (clap_EIR, dejina_EIR) are kept, marked superseded.
set -uo pipefail
E=/artifact/rell/workspace/exp
A=$E/eir/ablation
CD=/artifact/rell/workspace/exp/code/clap_dejina
PY=/artifact/rell/.venv/bin/python
SC=/artifact/rell/Scripts/scoring/score_candidates.py
S=$E/scores/cpu_seed42_eir
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/coreutils/keys.parquet')))")
cd $CD
for m in clap dejina; do
  src=$A/eir_inputs_noisa/clap-export; [ $m = dejina ] && src=$A/eir_inputs_noisa/dejina-pseudo
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed $m $src $A/emb/${m}_coreutils_EIR_noisa > $A/logs/embed_${m}_EIR_noisa.log 2>&1 \
    && $PY embed.py merge $A/emb/${m}_coreutils_EIR_noisa_pool $A/emb/${m}_coreutils_EIR_noisa --full-size $n >> $A/logs/embed_${m}_EIR_noisa.log 2>&1
  echo "$m embed exit $?"
  lab=${m}_EIR_noisa
  rm -rf $S/by_label/$lab/coreutils.partial
  CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-3 $PY $SC $E/lists/cpu_seed42_eir/coreutils $A/emb/${m}_coreutils_EIR_noisa_pool/full_embeddings.npy $S/by_label $lab --device cuda \
    > $A/logs/score_$lab.log 2>&1 && ln -sfn ../by_label/$lab/coreutils $S/coreutils/$lab && echo "scored $lab" || echo "FAIL $lab"
done
