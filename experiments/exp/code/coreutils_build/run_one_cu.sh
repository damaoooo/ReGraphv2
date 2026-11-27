#!/usr/bin/env bash
# Build ONE coreutils configuration (one row of cu_cells.tsv) in the cu95-trixie SIF and keep only the dataset programs.
# usage: run_one_cu.sh <row> <flags> <out>      (row = 1-based line of cu_cells.tsv = SLURM_ARRAY_TASK_ID)
#   flags  noinline (the released dataset) | inline (compiler defaults)
#   out    <out>/coreutils/<arch>-<compiler>-<opt>_<program> for the 107 programs in coreutils_names.txt, logs in <out>/logs
# Environment: SIF (path of cu95-trixie_1.sif), JOBS (make -j, default 8). Docker instead: ENGINE=docker.
set -euo pipefail
row=$1 flags=$2 out=$3
HERE=$(cd "$(dirname "$0")" && pwd)
read -r arch comp opt <<< "$(awk -v r="$row" 'NR == r' "$HERE/cu_cells.tsv")"
[ -n "${opt:-}" ] || { echo "no row $row" >&2; exit 2; }
tag=$arch-$comp-$opt
raw=$out/raw/$tag; mkdir -p "$raw" "$out/coreutils" "$out/logs"
args=(bash /b/build_cu.sh "$arch" "$comp" "$opt" "$flags" /b/src/coreutils-9.5.tar.xz /out)
if [ "${ENGINE:-sif}" = docker ]; then
  docker run --rm -e JOBS="${JOBS:-8}" -v "$HERE":/b:ro -v "$raw":/out cu95-trixie:1 "${args[@]}"
else
  runner=$(command -v apptainer || command -v singularity)
  "$runner" exec --cleanenv --env JOBS="${JOBS:-8}",TMPDIR=/tmp -B "$HERE":/b:ro -B "$raw":/out "${SIF:?set SIF}" "${args[@]}"
fi
n=0
while read -r name; do
  case $name in "${tag}_"*) ;; *) continue ;; esac
  [ -f "$raw/$name" ] || { echo "missing $name" >&2; exit 1; }
  mv -f "$raw/$name" "$out/coreutils/$name"; n=$((n + 1))
done < "$HERE/coreutils_names.txt"
mv -f "$raw/logs/"* "$out/logs/" 2>/dev/null || true
rm -rf "$raw"
echo "$tag $flags kept=$n"
