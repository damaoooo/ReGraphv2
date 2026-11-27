#!/usr/bin/env bash
# S5: Pool10000 for FSS / Catalog1 (Pool100 took ~2 s per task, so Pool10000 is minutes; plan §3.5 <= 1 day).
# usage: sig_p10000.sh <dataset> [variant]
D=$1
B=/artifact/rell/workspace/exp/baselines
PY=/artifact/rell/baseline/binary_function_similarity_rell/compiler_subset/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
for V in ${2:-original Oc}; do for m in fss catalog1; do
  nice $PY $B/scripts/score.py $D $m $B/pool/$D/$V/${m}_features /artifact/rell/workspace/exp/scores/cpu_seed42/$D/${m}_$V 10000 2 \
    > $B/logs/p10000_${D}_${m}_$V.log 2>&1 || echo "FAIL $D $m $V"
done; done
echo done > $B/logs/p10000_$D${2:+_$2}.exit
