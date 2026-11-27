#!/usr/bin/env bash
# S11 ablation, signature methods: EIR .re FSS hashing (author rell/fuzzy.py in rell-fss:cpu) + tables + signature
# indexes (compiler_subset.prepare_signatures), then FSS / Catalog1 for all three tiers (original, EIR, Oc) on
# cpu_seed42_eir, Pool100 and Pool10000. Original / Oc reuse the S5 indexes unchanged. <= 4 threads, nice.
set -euo pipefail
B=/artifact/rell/workspace/exp/baselines
C=$B/code/binary_function_similarity_rell
P=$B/pool/coreutils/EIR
A=/artifact/rell/workspace/exp/eir/ablation
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
S=/artifact/rell/workspace/exp/scores/cpu_seed42_eir/coreutils
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= LISTS=cpu_seed42_eir
if [ ! -f $P/fss_hashed/summary.json ]; then
  nice docker run --rm --name rell-fss-cu-EIR --network=none --cpus=4 --memory=24g -e CUDA_VISIBLE_DEVICES=-1 \
    -e OMP_NUM_THREADS=1 -e PYTHONPATH=/code -v $C:/repo:ro -v $P:/pool -w /repo rell-fss:cpu \
    python rell/fuzzy.py --method fss --input /pool/fss --output /pool/fss_hashed --workers 4
fi
nice $PY $A/sig_tables_eir.py
cd $C
for m in fss catalog1; do
  src=$P/fss_hashed/features.csv; [ $m = catalog1 ] && src=$P/catalog.csv
  [ -f $P/${m}_features/complete.json ] || nice $PY -m compiler_subset.prepare_signatures --functions $P/functions_$m.csv --source $src --method $m --output $P/${m}_features
done
for v in original EIR Oc; do for m in fss catalog1; do for pool in 100 10000; do
  nice $PY $A/abl_score.py coreutils $m $B/pool/coreutils/$v/${m}_features $S/${m}_$v $pool 4
done; done; done
echo done
