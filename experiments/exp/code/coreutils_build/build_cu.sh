#!/usr/bin/env bash
# Build one coreutils 9.5 configuration (inside cu95-trixie:1, Debian 13 gcc-14 / clang-19).
# Recipe recovered 2026-11-13: cross_compiling=yes (also for x64) + --disable-nls reproduces the released noinline
# binaries byte for byte (checked x64/arm64 gcc O0 107/107, see README).
# usage: build_cu.sh <arch> <compiler> <opt> <flags> <tarball> <out>
#   arch      arm32 arm64 mips32 mips64 ppc32 ppc64 x86 x64
#   compiler  gcc-14 | clang-19
#   opt       O0 O1 O2 O3
#   flags     noinline = -fno-inline -fno-inline-functions (the released dataset) | inline = compiler defaults
#   out       binaries land in <out>/<arch>-<compiler>-<opt>_<program> (the dataset's naming), log in <out>/logs/
set -euo pipefail
arch=$1 comp=$2 opt=$3 flags=$4 tarball=$5 out=$6
case $arch in
  arm32) t=arm-linux-gnueabi ;;  arm64) t=aarch64-linux-gnu ;;
  mips32) t=mips-linux-gnu ;;    mips64) t=mips64-linux-gnuabi64 ;;
  ppc32) t=powerpc-linux-gnu ;;  ppc64) t=powerpc64-linux-gnu ;;
  x86) t=i686-linux-gnu ;;       x64) t=x86_64-linux-gnu ;;
  *) echo "unknown arch $arch" >&2; exit 2 ;;
esac
case $flags in
  noinline) extra="-fno-inline -fno-inline-functions" ;;
  inline)   extra="" ;;
  *) echo "unknown flags $flags" >&2; exit 2 ;;
esac
case $comp in
  gcc-14)   cc="$t-gcc-14"; [ "$arch" = x64 ] && cc=gcc-14 ;;
  clang-19) cc="clang-19 --target=$t" ;;
  *) echo "unknown compiler $comp" >&2; exit 2 ;;
esac
host=$t; [ "$arch" = x64 ] && host=""
tag=$arch-$comp-$opt
work=$(mktemp -d "${TMPDIR:-/tmp}/cu_${tag}_XXXX"); trap 'rm -rf "$work"' EXIT
mkdir -p "$out/logs"; log=$out/logs/${tag}_${flags}.log
tar -C "$work" -xf "$tarball"; cd "$work"/coreutils-9.5
{
  FORCE_UNSAFE_CONFIGURE=1 ./configure ${host:+--host=$host} cross_compiling=yes --disable-nls ${CU_CONF_EXTRA:-} CC="$cc" CFLAGS="-$opt $extra" --quiet
  make -j"${JOBS:-8}"
} > "$log" 2>&1 || { echo "$tag $flags FAILED (log $log)"; exit 1; }
n=0
for f in src/*; do
  [ -f "$f" ] && [ -x "$f" ] || continue
  case $f in *.o|*.a|*.sh|*.pl|*.c|*.h) continue ;; esac
  file -b "$f" | grep -q '^ELF' || continue
  cp -p "$f" "$out/${tag}_$(basename "$f")"; n=$((n + 1))
done
echo "$tag $flags ok binaries=$n"
