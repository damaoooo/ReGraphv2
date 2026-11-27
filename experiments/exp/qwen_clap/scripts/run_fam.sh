#!/usr/bin/env bash
# S15 (2026-11-09): CodeXEmbed 400M/2B and Jina code embeddings 0.5B/1.5B, zero-shot, on asm_norm and oc_ir_canon of both test pools,
# 6 GPUs, then merge + score on cpu_seed42 (finalize_fam.sh, scorer unchanged). Start detached (ppid 1), not from a Claude shell.
set -uo pipefail
Q=/artifact/rell/workspace/exp/qwen_clap
W=/artifact/rell/workspace/models
cd $Q
declare -A IP=([gpu1]=10.0.0.47 [gpu2]=10.0.0.52)
sync_models() {
  h=$1; O=(-o BatchMode=yes); [ -n "${IP[$h]:-}" ] && O+=(-o "HostName=${IP[$h]}" -o "HostKeyAlias=$h.example.org")
  ssh "${O[@]}" $h "mkdir -p /home/user/r2qwen/models" || return 1
  rsync -a -e "ssh ${O[*]}" $W/SFR-Embedding-Code-400M_R $W/SFR-Embedding-Code-2B_R $W/jina-code-embeddings-0.5b $W/jina-code-embeddings-1.5b $h:/home/user/r2qwen/models/ || return 1
  echo "models synced $h $(date -Is)"
}
for h in gpu1 gpu2 pve1 pve2; do sync_models $h & done
wait
for hg in local:0 gpu1:0 gpu2:1 pve1:0 pve2:0 gpu2:0; do
  h=${hg%%:*}; g=${hg#*:}
  bash scripts/worker_fam.sh $h $g > logs/worker_fam_${h}_$g.log 2>&1 &
  sleep 20
done
wait
echo "workers finished $(date -Is)"
bash scripts/finalize_fam.sh
echo "finalize finished $(date -Is)"
ls -d $Q/claims_fam/FAILED_* 2>/dev/null && echo "SOME UNITS FAILED"
