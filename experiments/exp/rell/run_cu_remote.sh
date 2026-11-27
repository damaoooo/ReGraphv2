#!/usr/bin/env bash
# S4 coreutils: embed the coreutils pool subset of one level on a free remote GPU and copy the result back.
# usage: run_cu_remote.sh <host> <gpu> <level> <remote_work_dir> <model_dir_on_host_or_local:PATH>
#   model "local:<path>" = copy the workstation model dir to the host first; otherwise a path that exists on the host.
set -euo pipefail
h=$1 gpu=$2 L=$3 W=$4 M=$5
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
SSHO=(-o BatchMode=yes)
[ -n "${IP[$h]:-}" ] && SSHO+=(-o "HostName=${IP[$h]}" -o "HostKeyAlias=$h.example.org")
RSH="ssh ${SSHO[*]}"
E=/artifact/rell/workspace/exp/rell
ssh "${SSHO[@]}" "$h" "mkdir -p $W"
rsync -a -e "$RSH" "$E/cu_subsets/$L/" "$h:$W/cu_$L/"
rsync -a -e "$RSH" "$E/infer_subset.py" "$h:$W/"
if [[ $M == local:* ]]; then
  rsync -a -e "$RSH" "${M#local:}/" "$h:$W/model_$L/"; RM=$W/model_$L
else RM=$M; fi
ssh "${SSHO[@]}" "$h" "cd $W && CUDA_VISIBLE_DEVICES=$gpu nice /artifact/rell/.venv/bin/python infer_subset.py /artifact/rell-r2train $W/cu_$L $RM $W/cu_${L}_emb.npy 8 > $W/cu_$L.log 2>&1; echo rc=\$?"
rsync -a -e "$RSH" "$h:$W/cu_${L}_emb.npy" "$h:$W/cu_${L}_emb.metadata.json" "$h:$W/cu_$L.log" "$E/emb/"
ls -la "$E/emb/cu_${L}_emb.npy"
