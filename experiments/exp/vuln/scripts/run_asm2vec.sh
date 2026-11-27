#!/usr/bin/env bash
# S12 Asm2vec for one arm, the calls of baselines/scripts/asm2vec_test_pve.sh (walks with the training vocabulary, then
# inference -e 10 with the model). The walk vocabulary was deleted with pve /data; it is rebuilt from the model
# (asm2vec_vocab.py; validated on the R1 run: model wv == vocabulary.csv as sets).  usage: run_asm2vec.sh <original|Oc>
set -euo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
B=/artifact/rell/workspace/exp/baselines
P=$V/feat/$A
run() {
  local name=$1; shift
  nice docker run --rm --name vuln-$A-$name -e HOME=/tmp --cpus=4 --memory=40g --network=none \
    -e CUDA_VISIBLE_DEVICES=-1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e PYTHONHASHSEED=0 \
    -v $B/code/binary_function_similarity_rell:/repo:ro -v $V:/vuln -v $B/models/$A/asm2vec:/model:ro rell-asm2vec:cpu "$@" \
    > $V/logs/${A}_$name.log 2>&1
}
[ -s $V/vocab/$A/asm2vec_vocabulary.csv ] || run asm_vocab python /vuln/scripts/asm2vec_vocab.py /model /vuln/vocab/$A/asm2vec_vocabulary.csv
[ -f $P/asm_walks/complete.json ] || run asm_walks python /repo/Models/Asm2vec/i2v_preprocessing_serial.py -i /vuln/feat/$A/disasm \
  -o /vuln/feat/$A/asm_walks --workers 4 -v /vuln/vocab/$A/asm2vec_vocabulary.csv
[ -d $P/asm2vec_inference ] || run asm_infer python /repo/Models/Asm2vec/i2v.py --asm2vec --inference -e 10 -w 4 \
  --inputdir /vuln/feat/$A/asm_walks -o /vuln/feat/$A/asm2vec_inference -c /model
[ -f $P/asm2vec_features/complete.json ] || /artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python \
  $B/scripts/prepare_asm2vec.py $P/asm2vec_inference/embeddings.csv $P/keys.csv $A $P/asm2vec_features
echo "$A asm2vec done"
