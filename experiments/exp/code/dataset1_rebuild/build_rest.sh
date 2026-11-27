#!/usr/bin/env bash
# Second pass of the full rebuild after the build_cell.sh fixes (z3 -O3 patch, curl/clamav output paths, nmap FORTIFY):
# rebuild every cell of z3, curl, clamav, nmap, zlib (openssl and unrar from the first pass were verified correct).
# Old outputs of those projects are removed first. Then the per-binary check over all 7 projects.
set -uo pipefail
R=/artifact/rell/workspace/exp/code/dataset1_rebuild
O=$HOME/Dataset-1-rebuild/builds/noinline_noclone
for p in z3 curl clamav nmap zlib; do rm -rf "$O/$p"; rm -f "$O"/logs/${p}_*; done
echo "pass2 start $(date +%F' '%T)" >> "$O/run.log"
JOBS=4 bash "$R/run_cells.sh" "$O" 7 '$1=="z3" || $1=="curl" || $1=="clamav" || $1=="nmap" || $1=="zlib"' > /dev/null
/artifact/rell/.venv/bin/python -I "$R/check_outputs.py" "$O" > "$O/check.txt" 2>&1
echo "build_rest done $(date +%F' '%T)"; tail -1 "$O/check.txt"
