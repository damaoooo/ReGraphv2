#!/usr/bin/env bash
# Pass 3: rebuild every mips64 gcc-9 cell (hand-built gcc-9.1) in d1rebuild-disco-cross:1 (19.04, glibc 2.29 cross libs),
# then the full per-binary check.
set -uo pipefail
R=/artifact/rell/workspace/exp/code/dataset1_rebuild
O=$HOME/Dataset-1-rebuild/builds/noinline_noclone
/artifact/rell/.venv/bin/python -I "$R/finalize_cells.py" | tail -3
for p in clamav curl nmap openssl unrar z3 zlib; do rm -rf "$O/$p/mips64-gcc-9-"*; rm -f "$O/logs/${p}_do_gcc_mips_9_64_9_"*; done
echo "pass3 start $(date +%F' '%T)" >> "$O/run.log"
JOBS=8 bash "$R/run_cells.sh" "$O" 6 '$6=="mips64" && $7=="gcc" && $4=="9"' > /dev/null
/artifact/rell/.venv/bin/python -I "$R/check_outputs.py" "$O" > "$O/check.txt" 2>&1
echo "pass3 done $(date +%F' '%T)"; tail -1 "$O/check.txt"; grep -v "^ok binaries" "$O/check.txt" | head
