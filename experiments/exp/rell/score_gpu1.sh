#!/usr/bin/env bash
# S4: score ReLL pool embeddings on gpu1's (free) GPU with the unchanged score_candidates.py, then copy the published
# result dirs back to scores/cpu_seed42/by_label/rell_<L>/<dataset> and link scores/cpu_seed42/<dataset>/rell_<L>.
# The lists on gpu1 are an rsync copy of lists/cpu_seed42 (MANIFEST sha256 recorded by the scorer).
# usage: score_gpu1.sh <dataset>:<level> ...
set -uo pipefail
E=/artifact/rell/workspace/exp
SSHO=(-o BatchMode=yes -o HostName=10.0.0.47 -o HostKeyAlias=gpu1.example.org)
RSH="ssh ${SSHO[*]}"
W=/home/user/r2eval
for item in "$@"; do
  ds=${item%%:*} L=${item##*:}
  [ -d "$E/scores/cpu_seed42/by_label/rell_$L/$ds" ] && { echo "skip $item"; continue; }
  rsync -a -e "$RSH" "$E/rell/emb/${ds}_${L}_pool.npy" "gpu1:$W/emb/"
  ssh "${SSHO[@]}" gpu1 "cd $W && rm -rf scores/rell_$L/$ds.partial && CUDA_VISIBLE_DEVICES=0 nice /artifact/rell/.venv/bin/python score_candidates.py lists/$ds emb/${ds}_${L}_pool.npy scores rell_$L --device cuda > score_${ds}_$L.log 2>&1; echo rc=\$?"
  mkdir -p "$E/scores/cpu_seed42/by_label/rell_$L" "$E/scores/cpu_seed42/$ds"
  rsync -a -e "$RSH" "gpu1:$W/scores/rell_$L/$ds" "$E/scores/cpu_seed42/by_label/rell_$L/"
  rsync -a -e "$RSH" "gpu1:$W/score_${ds}_$L.log" "$E/rell/"
  ln -sfn "../by_label/rell_$L/$ds" "$E/scores/cpu_seed42/$ds/rell_$L"
  python3 -c "import json;r=json.load(open('$E/scores/cpu_seed42/by_label/rell_$L/$ds/results.json'));print('$item', {t:(v['pool100']['R1'],v['pool10000']['R1']) for t,v in r['tasks'].items()})"
done
