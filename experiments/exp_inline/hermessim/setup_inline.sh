#!/usr/bin/env bash
# inline ablation: HermesSim work dir (copy of exp/hermessim/setup_local.sh with inline CSVs, SOG and vocab sizes).
# dbs_<v>/Dataset-1 from the round-2 local CSVs (symlinks), and writes the two e00_major configs: identical to
# 10-27 e00_major.json except n_node_attr (= SOG vocab size: original 465, Oc 577) and featuresdir.
set -euo pipefail
H=/artifact/rell/workspace/exp_inline/hermessim
SRC=/artifact/HermesSim-cluster
mkdir -p $H/code $H/outputs
rsync -a --exclude=__pycache__ $SRC/model $SRC/pyproject.toml $SRC/uv.lock $H/code/
for v in original Oc; do
  D=$H/dbs_$v/Dataset-1; mkdir -p $D/pairs/validation $H/dbs_$v/coreutils
  L=/artifact/rell/workspace/exp_inline/s6_hermes/out/local_dbs/$v
  ln -sfn $L/Dataset-1/training_Dataset-1.csv $D/training_Dataset-1.csv
  ln -sfn $L/Dataset-1/validation_Dataset-1.csv $D/validation_Dataset-1.csv
  ln -sfn $L/Dataset-1/testing_Dataset-1.csv $D/testing_Dataset-1.csv
  ln -sfn $L/Dataset-1/pairs/validation/validation_functions.csv $D/pairs/validation/validation_functions.csv
  ln -sfn $L/coreutils/testing_coreutils.csv $H/dbs_$v/coreutils/testing_coreutils.csv
done
python3 - <<'PY'
import json
H='/artifact/rell/workspace/exp_inline/hermessim'
base=json.load(open('/artifact/HermesSim-cluster/model/configures/e00_major.json'))
for v, n in (('original', 504), ('Oc', 675)):  # inline SOG vocab (hermessim-inline/vocab_sizes.tsv)
    c=json.loads(json.dumps(base))
    c['sog']['encoder']['embed']['n_node_attr']=n
    c['sog']['args']['featuresdir']=f'/artifact/rell/workspace/data/hermessim-inline/{v}/pcode_sog'
    json.dump(c, open(f'{H}/code/model/configures/e00_major_inline_{v}.json','w'), indent=4)
    print(v, json.dumps(c['sog']))
PY
