#!/usr/bin/env bash
# DEJINA zero-shot: embed Cluster's pseudo-code export (~/Downloads/rell/workspace/data/dejina-pseudo/{original,Oc}/<ds>_*.jsonl)
# with clap_dejina/embed.py unchanged (DEJINA checkpoint, mean pooling, max 1024 tokens, bf16 autocast, L2 norm),
# merge per pool, score on cpu_seed42 with score_candidates.py (1866e945...) on the local 5090.
# GPUs: Dataset-1 original -> local 5090 (shard 0) + gpu1 (shard 1); Dataset-1 Oc -> pve1 + pve2;
#       coreutils original then Oc -> gpu2 GPU1. One rsync stream per host; remote work dirs are deleted at the end.
set -uo pipefail
E=/artifact/rell/workspace/exp
D=$E/dejina
X=/artifact/rell/workspace/data/dejina-pseudo
CD=/artifact/rell/workspace/exp/code/clap_dejina
SC=/artifact/rell/Scripts/scoring/score_candidates.py
PY=/artifact/rell/.venv/bin/python
mkdir -p $D/logs $D/emb
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
declare -A WD=([local]=$D/work [gpu1]=/home/user/r2dejina [gpu2]=/home/user/r2dejina [pve1]=/data/r2dejina [pve2]=/data/r2dejina)
sshopt() { local o=(-o BatchMode=yes); [ -n "${IP[$1]:-}" ] && o+=(-o "HostName=${IP[$1]}" -o "HostKeyAlias=$1.example.org"); echo "${o[@]}"; }

# job: host gpu dataset variant shard shards
job() {
  local h=$1 g=$2 ds=$3 v=$4 k=$5 n=$6 W=${WD[$1]} name=${3}_${4}_s${5}of${6}
  if [ "$h" = local ]; then
    mkdir -p $W/export/${ds}_$v $W/emb $W/src/DEJINA
    cp -u $CD/embed.py $W/; cp -ru $CD/src/DEJINA/checkpoint $W/src/DEJINA/
    cp -u $X/$v/${ds}_*.jsonl $W/export/${ds}_$v/
    (cd $W && CUDA_VISIBLE_DEVICES=$g nice $PY embed.py embed dejina export/${ds}_$v emb/$name --shard $k --shards $n) > $D/logs/$name.log 2>&1
  else
    local O; O=$(sshopt $h); local RSH="ssh $O"
    ssh $O $h "mkdir -p $W/export/${ds}_$v $W/emb $W/src/DEJINA"
    rsync -a -e "$RSH" $CD/embed.py $h:$W/
    rsync -a -e "$RSH" $CD/src/DEJINA/checkpoint $h:$W/src/DEJINA/
    rsync -a -e "$RSH" $X/$v/${ds}_*.jsonl $h:$W/export/${ds}_$v/
    ssh $O $h "cd $W && CUDA_VISIBLE_DEVICES=$g nice $PY embed.py embed dejina export/${ds}_$v emb/$name --shard $k --shards $n" > $D/logs/$name.log 2>&1
    rsync -a -e "$RSH" $h:$W/emb/$name $D/emb/
  fi
  [ "$h" = local ] && rsync -a $W/emb/$name $D/emb/
  [ -f $D/emb/$name/embeddings.npy ] && echo "embedded $name on $h $(date -Is)" || echo "FAIL $name on $h"
}

job local 0 dataset1 original 0 2 &
job gpu1 0 dataset1 original 1 2 &
job pve1 0 dataset1 Oc 0 2 &
job pve2 0 dataset1 Oc 1 2 &
( job gpu2 1 coreutils original 0 1; job gpu2 1 coreutils Oc 0 1 ) &
wait

for ds in dataset1 coreutils; do
  n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools/$ds/keys.parquet')))")
  for v in original Oc; do
    lab=dejina_zs_$v
    dirs=$(ls -d $D/emb/${ds}_${v}_s*of*)
    $PY $CD/embed.py merge $D/emb/${ds}_${v}_pool $dirs --full-size $n > $D/logs/merge_${ds}_$v.log 2>&1
    $PY - <<EOF || { echo "ZERO ROWS in ${ds}_$v, not scoring"; continue; }
import numpy as np, sys
e = np.load('$D/emb/${ds}_${v}_pool/full_embeddings.npy', mmap_mode='r')
z = int((np.abs(e).sum(1) == 0).sum()); print('${ds}_$v rows', len(e), 'zero rows', z)
sys.exit(1 if z else 0)
EOF
    mkdir -p $E/scores/cpu_seed42/by_label/$lab
    rm -rf $E/scores/cpu_seed42/by_label/$lab/$ds.partial
    CUDA_VISIBLE_DEVICES=0 nice $PY $SC $E/lists/cpu_seed42/$ds $D/emb/${ds}_${v}_pool/full_embeddings.npy \
      $E/scores/cpu_seed42/by_label $lab --device cuda > $D/logs/score_${ds}_$v.log 2>&1 || { echo "score FAIL ${ds}_$v"; continue; }
    ln -sfn ../by_label/$lab/$ds $E/scores/cpu_seed42/$ds/$lab
    echo "scored ${ds}_$v $(date -Is)"
  done
done

for h in gpu1 gpu2 pve1 pve2; do ssh $(sshopt $h) $h "rm -rf ${WD[$h]}" && echo "cleaned $h"; done
rm -rf $D/work
echo "dejina finished $(date -Is)"
