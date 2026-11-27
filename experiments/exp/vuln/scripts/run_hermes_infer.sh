#!/usr/bin/env bash
# S12 HermesSim inference (model/main.py testing mode, as hermessim/infer_cu.sh) per arm and preprocessing group on the
# local 5090, then one feature dir per arm (emb/hermes_<arm>: functions.csv + embeddings.npy, rows = vuln rows).
set -uo pipefail
V=/artifact/rell/workspace/exp/vuln
H=/artifact/rell/workspace/exp/hermessim
PY=/artifact/HermesSim-cluster/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
for arm in original Oc; do
  /home/user/miniconda3/envs/hermessim/bin/python $V/scripts/hermes_infer_vuln.py $arm
  for d in $V/hermes/infer/$arm/*/; do
    [ -f $d/vuln/testing.pkl ] && continue
    (cd $H/code && nice taskset -c 0-3 $PY -B model/main.py --dataset one --config $d/infer.json -o $d --inputdir $d > $d/infer.log 2>&1)
    echo "$arm $d exit $?"
  done
  $PY - <<EOF
import pickle, numpy as np, pandas as pd, torch, glob, os
X, R = [], []
for d in sorted(glob.glob('$V/hermes/infer/$arm/*/')):
    e = pickle.load(open(d + 'vuln/testing.pkl', 'rb'))
    e = e.float().numpy() if isinstance(e, torch.Tensor) else np.asarray(e, dtype=np.float32)
    c = pd.read_csv(d + 'testing.csv')
    assert len(c) == len(e), (d, len(c), e.shape)
    X.append(e); R.append(c.pool_row.to_numpy())
X, R = np.concatenate(X), np.concatenate(R)
assert np.isfinite(X).all() and len(set(R)) == len(R)
o = '$V/emb/hermes_$arm'; os.makedirs(o, exist_ok=True)
pd.DataFrame({'full_pool_index': R}).to_csv(o + '/functions.csv', index=False)
np.save(o + '/embeddings.npy', X)
print('$arm hermes rows', len(R), 'dim', X.shape[1], 'zero rows', int((np.abs(X).sum(1) == 0).sum()))
EOF
done
