#!/usr/bin/env bash
# Full Dataset-1 rebuild, locally: all 1,539 cells of cells_final.tsv, 7 cells at a time, make -j4 each (28 threads;
# leaves a few cores free). Then the per-binary check against the released Dataset-1.
# Output: ~/Dataset-1-rebuild/builds/noinline_noclone/<project>/<cell>/..., logs/, run.log, check.txt
set -uo pipefail
R=/artifact/rell/workspace/exp/code/dataset1_rebuild
O=$HOME/Dataset-1-rebuild/builds/noinline_noclone
mkdir -p "$O"
echo "start $(date +%F' '%T)" > "$O/run.log"
JOBS=4 bash "$R/run_cells.sh" "$O" 7 '1' > /dev/null
/artifact/rell/.venv/bin/python -I "$R/check_outputs.py" "$O" > "$O/check.txt" 2>&1
echo "build_all done $(date +%F' '%T)"; tail -1 "$O/check.txt"
