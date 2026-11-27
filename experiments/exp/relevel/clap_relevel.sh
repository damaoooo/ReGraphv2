#!/usr/bin/env bash
# 2026-11-10: CLAP (zero-shot, clap_dejina/embed.py unchanged, same settings as S7) on the O0 .re / O3 .re export of one test pool,
# merged to the pool size, scored with score_candidates.py (unchanged) as clap_zs_<V>.
# usage: clap_relevel.sh <dataset> <O0|O3>
set -euo pipefail
D=$1; V=$2
E=/artifact/rell/workspace/exp; R=$E/relevel
CD=$E/code/clap_dejina; PY=/artifact/rell/.venv/bin/python
n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$D/keys.parquet')))")
src=/artifact/rell/workspace/data/clap-export-$V/${D}_$V/$V
# Cluster's corrected export (2026-11-10: extern stubs no longer matched) wins when present
[ -d /artifact/rell/workspace/data/clap-export-$V/${D}_${V}_v2/$V ] && src=/artifact/rell/workspace/data/clap-export-$V/${D}_${V}_v2/$V
cd $CD
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed clap $src $R/emb/clap_${D}_$V
dirs=($R/emb/clap_${D}_$V)
al=/artifact/rell/workspace/data/clap-export-$V/${D}_${V}_alias/$V
if [ -d $al ]; then  # O3: rows whose function LLVM merged into another (alias at the same address), exported by Cluster separately
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed clap $al $R/emb/clap_${D}_${V}_alias; dirs+=($R/emb/clap_${D}_${V}_alias)
fi
$PY embed.py merge $R/emb/clap_${D}_${V}_pool "${dirs[@]}" --full-size $n
# rows with no function in the .re are all-zero after merge; a zero vector ties with everything and would rank 1 under the
# frozen strict-greater rule, so give each a fixed random unit vector (seed 0) instead: effectively a miss
$PY - <<PYX
import numpy as np
p='$R/emb/clap_${D}_${V}_pool/full_embeddings.npy'; e=np.load(p, mmap_mode='r+'); z=np.where(~e.any(1))[0]
rng=np.random.default_rng(0)
for i in z: v=rng.standard_normal(e.shape[1]).astype(np.float32); e[i]=v/np.linalg.norm(v)
e.flush(); print('zero rows replaced', len(z))
PYX
CUDA_VISIBLE_DEVICES=0 $PY /artifact/rell/Scripts/scoring/score_candidates.py $E/lists/cpu_seed42/$D $R/emb/clap_${D}_${V}_pool/full_embeddings.npy $E/scores/cpu_seed42/by_label clap_zs_$V --device cuda
ln -sfn ../by_label/clap_zs_$V/$D $E/scores/cpu_seed42/$D/clap_zs_$V
echo "clap done $D $V $(date -Is)"
