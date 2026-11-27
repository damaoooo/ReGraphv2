#!/usr/bin/env bash
# S5, local light work (<= 4 threads, nice): FSS hashing (author rell/fuzzy.py in rell-fss:cpu), function tables,
# FSS / Catalog1 signature indexes (compiler_subset.prepare_signatures), then Pool100 scoring with score.py.
# usage: signatures_local.sh <dataset> <original|Oc>
set -euo pipefail
D=$1; V=$2
B=/artifact/rell/workspace/exp/baselines
C=$B/code/binary_function_similarity_rell
P=$B/pool/$D/$V
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
S=/artifact/rell/workspace/exp/scores/cpu_seed42/$D
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
if [ ! -f $P/fss_hashed/summary.json ]; then
  nice docker run --rm --name rell-fss-$D-$V --network=none --cpus=${FSS_CPUS:-4} --memory=24g -e CUDA_VISIBLE_DEVICES=-1 \
    -e OMP_NUM_THREADS=1 -e PYTHONPATH=/code -v $C:/repo:ro -v $P:/pool -w /repo rell-fss:cpu \
    python rell/fuzzy.py --method fss --input /pool/fss --output /pool/fss_hashed --workers ${FSS_CPUS:-4}
fi
nice $PY $B/scripts/sig_tables.py $D $V
cd $C
for m in fss catalog1; do
  src=$P/fss_hashed/features.csv; [ $m = catalog1 ] && src=$P/catalog.csv
  nice $PY -m compiler_subset.prepare_signatures --functions $P/functions_$m.csv --source $src --method $m --output $P/${m}_features
done
for m in fss catalog1; do
  nice $PY $B/scripts/score.py $D $m $P/${m}_features $S/${m}_$V 100 2
done
