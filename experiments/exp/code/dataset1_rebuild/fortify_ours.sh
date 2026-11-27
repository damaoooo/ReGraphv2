#!/usr/bin/env bash
# FORTIFY *_chk count in our rebuilt nmap, same cells as fortify_check.sh on the Talos release.
B=$HOME/Dataset-1-rebuild/builds/noinline_noclone/nmap
for c in x64-gcc-7-O0 x64-gcc-7-O2 x64-clang-9-O2 x86-gcc-5-O1 arm32-gcc-7-O2 arm64-gcc-7-O2 mips32-gcc-5-O2 mips32-clang-9-O2; do
  printf '%-22s _chk symbols: %s\n' "$c" "$(nm -D "$B/$c/nmap" 2>/dev/null | grep -c '_chk')"
done
