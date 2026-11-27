#!/usr/bin/env bash
# Full binary inventories only. Run from the repository root; all artifacts stay here.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${IDADIR:?Set IDADIR to the IDA9.4 installation}"
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
workers=${RELL_IDA_WORKERS:-24}
memory=${RELL_IDA_MEMORY_GIB:-5}
mkdir -p artifacts/logs
variants=("$@")
if [[ ${#variants[@]} -eq 0 ]]; then variants=(original Oc O3); fi
status=0
for variant in "${variants[@]}"; do
  case "$variant" in original|Oc|O3) ;; *) echo "Invalid variant: $variant" >&2; exit 2 ;; esac
  extra=()
  if [[ "$variant" != original ]]; then extra=(--require-mapped-identities); fi
  .venv/bin/python -m rell.ida --manifest "artifacts/ida_${variant}_manifest.json" \
    --output "data/ida/fresh/${variant}" --stage flowchart --workers "$workers" \
    --license-slots "$workers" --memory-gib "$memory" --timeout 7200 "${extra[@]}" \
    >> "artifacts/logs/fresh_${variant}_flowchart.log" 2>&1
  rc=$?
  echo "$rc" > "artifacts/logs/fresh_${variant}_flowchart.exit"
  echo "$(date -Is) $variant flowchart exit=$rc"
  if [[ "$rc" != 0 ]]; then status=1; fi
done
exit "$status"
