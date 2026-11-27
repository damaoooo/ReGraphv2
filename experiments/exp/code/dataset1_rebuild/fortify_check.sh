#!/usr/bin/env bash
# Did Talos build nmap with _FORTIFY_SOURCE? Count FORTIFY *_chk imports in released nmap binaries per cell
# (arguments: directory, then cell names like x64-gcc-7-O2).
d=$1; shift
for c in "$@"; do
  printf '%-22s _chk symbols: %s\n' "$c" "$(nm -D "$d/${c}_nmap" 2>/dev/null | grep -c '_chk')"
done
