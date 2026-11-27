#!/usr/bin/env bash
# Fetch the third-party code and model weights used by the experiments (none of them is redistributed here).
#
#   bash third_party/fetch_third_party.sh [all|baselines|clap|qwen]
#
# baselines  Cisco Talos binary_function_similarity at the commit our fork is based on, with our overlay
#            (third_party/binary_function_similarity/overlay, listed in OVERLAY_FILES.tsv: A = added, M = modified)
#            -> third_party/binary_function_similarity/src
# clap       CLAP code (GitHub Hustcw/CLAP) and the released clap-asm weights at the snapshot we used
# qwen       Qwen3-Embedding-0.6B / -4B at the snapshots we used (zero-shot baselines)
# DEJINA is not fetched automatically: obtain the released DEJINA checkpoint from its authors (Shi et al., 2025) and place
# it at third_party/DEJINA/checkpoint. The checkpoint we used has model.safetensors with sha256
# 228b1d6bbde8b36b730381d84cc75ea6294a7d7c55a2c275c9f16c3c0db75d39.
#
# The experiment scripts read these components at fixed places; this script links them there:
#   baselines -> $RELL_ROOT/workspace/exp/baselines/code/binary_function_similarity_rell
#                $RELL_ROOT/baseline/binary_function_similarity_rell            (older scripts)
#   CLAP code -> experiments/exp/code/clap_dejina/src/CLAP                       (embed.py resolves src/ next to itself)
#   DEJINA    -> experiments/exp/code/clap_dejina/src/DEJINA  (if third_party/DEJINA/checkpoint exists)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
RELL_ROOT="${RELL_ROOT:-/artifact/rell}"
WHAT="${1:-all}"

link() {  # link <target> <link path>
  mkdir -p "$(dirname "$2")"
  ln -sfn "$1" "$2"
  echo "  linked $2 -> $1"
}

BFS_COMMIT=f0da093ed5662de51182822991ebee68c1a93cc2
CLAP_HF_REVISION=620f4beba2edce172e8f35e263399716494950c9
QWEN06B_REVISION=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
QWEN4B_REVISION=5cf2132abc99cad020ac570b19d031efec650f2b

baselines() {
  local dst="$HERE/binary_function_similarity/src"
  if [ ! -d "$dst" ]; then
    git clone https://github.com/Cisco-Talos/binary_function_similarity.git "$dst"
  fi
  git -C "$dst" checkout --quiet "$BFS_COMMIT"
  cp -a "$HERE/binary_function_similarity/overlay/." "$dst/"
  echo "baselines: upstream $BFS_COMMIT + $(wc -l < "$HERE/binary_function_similarity/OVERLAY_FILES.tsv") overlay files in $dst"
  link "$dst" "$RELL_ROOT/workspace/exp/baselines/code/binary_function_similarity_rell"
  link "$dst" "$RELL_ROOT/baseline/binary_function_similarity_rell"
  echo "  next: (cd $dst && uv sync) and (cd $dst/compiler_subset && uv sync)   # the .venv paths the scripts call"
  echo "        g++ -O3 -shared -fPIC -o $dst/compiler_subset/libexact_ranks.so $dst/compiler_subset/exact_ranks.cpp"
}

clap() {
  [ -d "$HERE/CLAP" ] || git clone https://github.com/Hustcw/CLAP.git "$HERE/CLAP"
  link "$HERE/CLAP" "$REPO/experiments/exp/code/clap_dejina/src/CLAP"
  if [ -d "$HERE/DEJINA/checkpoint" ]; then
    link "$HERE/DEJINA" "$REPO/experiments/exp/code/clap_dejina/src/DEJINA"
  else
    echo "  DEJINA: place the checkpoint at $HERE/DEJINA/checkpoint and rerun 'clap' to link it"
  fi
  python - <<PY
from huggingface_hub import snapshot_download
print(snapshot_download('hustcw/clap-asm', revision='$CLAP_HF_REVISION'))
PY
}

qwen() {
  python - <<PY
from huggingface_hub import snapshot_download
for repo, rev in (('Qwen/Qwen3-Embedding-0.6B', '$QWEN06B_REVISION'), ('Qwen/Qwen3-Embedding-4B', '$QWEN4B_REVISION')):
    print(snapshot_download(repo, revision=rev))
PY
}

case "$WHAT" in
  all) baselines; clap; qwen ;;
  baselines|clap|qwen) "$WHAT" ;;
  *) echo "usage: $0 [all|baselines|clap|qwen]" >&2; exit 2 ;;
esac
