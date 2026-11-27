#!/usr/bin/env bash
# S12 signature methods for one arm, as eir/ablation/run_sig.sh: FSS hashing (author rell/fuzzy.py in rell-fss:cpu),
# function tables, signature indexes (compiler_subset.prepare_signatures).  usage: run_sig.sh <original|Oc>
set -euo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
B=/artifact/rell/workspace/exp/baselines
C=$B/code/binary_function_similarity_rell
P=$V/feat/$A
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
if [ ! -f $P/fss_hashed/summary.json ]; then
  nice docker run --rm --name vuln-fss-$A --network=none --cpus=2 --memory=16g -e CUDA_VISIBLE_DEVICES=-1 \
    -e OMP_NUM_THREADS=1 -e PYTHONPATH=/code -v $C:/repo:ro -v $P:/pool -w /repo rell-fss:cpu \
    python rell/fuzzy.py --method fss --input /pool/fss --output /pool/fss_hashed --workers 2 > $V/logs/${A}_fss_hash.log 2>&1
fi
nice $PY $V/scripts/sig_tables_vuln.py $A
cd $C
for m in fss catalog1; do
  src=$P/fss_hashed/features.csv; [ $m = catalog1 ] && src=$P/catalog.csv
  [ -f $P/${m}_features/complete.json ] || nice $PY -m compiler_subset.prepare_signatures --functions $P/functions_$m.csv \
    --source $src --method $m --output $P/${m}_features > $V/logs/${A}_${m}_prepare.log 2>&1
done
echo "$A signatures done"
