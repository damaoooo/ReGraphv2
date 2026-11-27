#!/usr/bin/env bash
# Verify R2 deliveries on workstation: sha256 of every directory that has a SHA256SUMS, and presence of UPLOAD_COMPLETE.
R=$HOME/Dataset-1-R2
find "$R" -name SHA256SUMS | sort | while read -r s; do
  d=$(dirname "$s")
  bad=$(cd "$d" && sha256sum -c --quiet SHA256SUMS 2>&1 | grep -c -v '^$')
  n=$(grep -c . "$s")
  up=$( [ -e "$d/UPLOAD_COMPLETE.txt" ] && echo yes || echo no )
  printf '%-58s files %5s  mismatches %3s  UPLOAD_COMPLETE %s\n' "${d#$R/}" "$n" "$bad" "$up"
done
