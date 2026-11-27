#!/usr/bin/env bash
# Build ONE Dataset-1 cell (one data row of a cell list) in its toolchain container.
# usage: run_one_cell.sh <cells.tsv> <row> <flags> <out>
#   cells.tsv  cells_final.tsv format (header + project script function version opt arch compiler image)
#   row        1-based data row (= SLURM_ARRAY_TASK_ID on a cluster)
#   flags      talos | noinline | noinline_noclone | inline   (see build_cell.sh)
#   out        output root: <out>/<project>/<cell>/ and <out>/logs/
# Environment:
#   ENGINE   docker (default; images by tag) | sif (Apptainer/Singularity; SIF_DIR/<image with ':' -> '_'>.sif)
#   SIF_DIR  directory with the .sif files (ENGINE=sif)
#   TALOS    host path of Talos "Compilation scripts/library_compilation"
#   SRC      host path of the source trees (<SRC>/<project>), DEPS host path of the clamav deps (<DEPS>/{zlib,openssl})
#   JOBS     make -j inside the cell (default 8)
set -euo pipefail
cells=$1 row=$2 flags=$3 out=$4
HERE=$(cd "$(dirname "$0")" && pwd)
: "${TALOS:?set TALOS}" "${SRC:?set SRC}" "${DEPS:?set DEPS}"
ENGINE=${ENGINE:-docker} JOBS=${JOBS:-8}
line=$(awk -v r="$row" 'NR == r + 1' "$cells")
[ -n "$line" ] || { echo "no row $row in $cells" >&2; exit 2; }
IFS=$'\t' read -r proj script fn ver opt arch comp image <<< "$line"
optn=${opt#O}
mkdir -p "$out/logs"
args=(bash /rebuild/build_cell.sh "$proj" "$fn" "$ver" "$optn" "$flags" "/src/$proj" /out)
case $ENGINE in
  docker)
    docker run --rm -e JOBS="$JOBS" -e SCRIPT="$script" -e TALOS=/talos \
      -v "$TALOS":/talos:ro -v "$HERE":/rebuild:ro -v "$SRC":/src:ro -v "$DEPS":/deps:ro -v "$out":/out \
      "$image" "${args[@]}" ;;
  sif)
    : "${SIF_DIR:?set SIF_DIR}"
    sif=$SIF_DIR/${image//:/_}.sif
    runner=$(command -v apptainer || command -v singularity)
    "$runner" exec --cleanenv --env JOBS="$JOBS",SCRIPT="$script",TALOS=/talos,TMPDIR=/tmp \
      -B "$TALOS":/talos:ro -B "$HERE":/rebuild:ro -B "$SRC":/src:ro -B "$DEPS":/deps:ro -B "$out":/out \
      "$sif" "${args[@]}" ;;
  *) echo "unknown ENGINE $ENGINE" >&2; exit 2 ;;
esac
