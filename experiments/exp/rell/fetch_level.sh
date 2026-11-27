#!/usr/bin/env bash
# S4: copy one remote level's test_embeddings.npy (+ results, exit code, logs) and model dir back to the workstation.
# usage: fetch_level.sh <host> <level>
set -euo pipefail
h=$1 L=$2
l=${L,,}
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
SSHO=(-o BatchMode=yes)
[ -n "${IP[$h]:-}" ] && SSHO+=(-o "HostName=${IP[$h]}" -o "HostKeyAlias=$h.example.org")
RSH="ssh ${SSHO[*]}"
D=/artifact/rell-r2train/runs/dataset1_r2_${l}_fused
E=/artifact/rell/workspace/exp/rell
mkdir -p "$E/runs/$l" "$E/models/$L"
for f in test_embeddings.npy test_results.md EXIT_CODE eval_rerun.log run_resume.log; do
  rsync -a -e "$RSH" "$h:$D/$f" "$E/runs/$l/" 2>/dev/null || true
done
rsync -a -L -e "$RSH" "$h:$D/model_cfg_ddg/" "$E/models/$L/"
ls -la "$E/runs/$l"
