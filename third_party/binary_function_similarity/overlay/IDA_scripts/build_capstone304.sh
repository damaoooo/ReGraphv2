#!/usr/bin/env bash
# Reproduce the author's Capstone core; the old PyPI Python wheel omits its .so.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
build_root="${CAPSTONE_BUILD_ROOT:-$repo_root/artifacts/vendor}"
mkdir -p "$build_root"
archive="$build_root/capstone-3.0.4.tar.gz"
if [[ ! -f "$archive" ]]; then
  curl -fL --retry 2 https://github.com/capstone-engine/capstone/archive/refs/tags/3.0.4.tar.gz -o "$archive"
fi
printf '%s  %s\n' 5d6dadf5864c56f8de66c66088fa68e849d0bff6577865a4f81b6f23112b14f2 "$archive" | sha256sum --check
if [[ ! -d "$build_root/capstone-3.0.4" ]]; then
  tar -xzf "$archive" -C "$build_root"
fi
make -C "$build_root/capstone-3.0.4" -j2 CAPSTONE_ARCHS='arm aarch64 mips x86'
printf 'Use --capstone-library-dir %s/capstone-3.0.4\n' "$build_root"
