#!/usr/bin/env bash
# Link the experiment code into the workspace it was written for.
#
# The experiment scripts address code and data through one fixed layout:
#   /artifact/rell                     this repository
#   /artifact/rell/workspace/data      delivered datasets (lifted IR, features, exports)
#   /artifact/rell/workspace/exp       main experiments: code (from experiments/exp) + pools, lists, embeddings, scores
#   /artifact/rell/workspace/exp_inline  inlining ablation: code (from experiments/exp_inline) + its own outputs
# Code and outputs share directories (e.g. exp/dejina/run_dejina.sh writes exp/dejina/emb), so the code is linked into
# the workspace instead of being run from experiments/.
#
#   bash experiments/install.sh            # links into $RELL_ROOT/workspace (RELL_ROOT defaults to /artifact/rell)
#
# If the repository is not at /artifact/rell, create the link first:  sudo mkdir -p /artifact && sudo ln -s "$PWD" /artifact/rell
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELL_ROOT="${RELL_ROOT:-/artifact/rell}"
if [ "$(cd "$RELL_ROOT" 2>/dev/null && pwd -P)" != "$(cd "$HERE/.." && pwd -P)" ]; then
  echo "warning: $RELL_ROOT is not this checkout ($(cd "$HERE/.." && pwd)); the scripts hard-code /artifact/rell" >&2
fi
n=0
for tree in exp exp_inline; do
  while IFS= read -r -d '' f; do
    rel="${f#"$HERE/$tree/"}"
    dst="$RELL_ROOT/workspace/$tree/$rel"
    mkdir -p "$(dirname "$dst")"
    ln -sfn "$f" "$dst"
    n=$((n + 1))
  done < <(find "$HERE/$tree" -type f -print0)
done
mkdir -p "$RELL_ROOT/workspace/data"
echo "linked $n experiment files into $RELL_ROOT/workspace/{exp,exp_inline}"
