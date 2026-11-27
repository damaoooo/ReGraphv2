#!/usr/bin/env bash
# .ll -> .bc (task2 -O0: llvm-as only, as for the production O0 tier) -> .re (task4, clang 18 -m32|-m64 -c -fno-inline -fno-pic -fno-pie)
# then the production .re-only rename for ppc64 sort: @.debug_line -> @_debug_line (ELFv1 entry symbol clashes with the DWARF
# section name in the x86 assembler; same 8 builds as Coreutils-R2-O0-re NOTES).
set -uo pipefail
ds=$1 n=${2:-28}
D=/artifact/rell/workspace/data/mgen/$ds/ll
cd /artifact/rell/Scripts
../.venv/bin/python task2_reoptimize.py --input-path $D --opt-level O0 --workers $n --resume 2>&1 | tail -3
../.venv/bin/python task4_recompile.py --input-path $D --workers $n --resume 2>&1 | tail -3
# fallback for builds task4 could not compile: the two production .re-only renames (Coreutils/Dataset-1 R2 NOTES):
#   @.debug_line -> @_debug_line (ppc64 ELFv1 sort) and @.L<x> -> @_L<x> (assembler-local prefix); the .bc is unchanged.
for ll in $(find $D -name '*.ll' ! -name '*.sanitized.ll'); do
  bc=${ll%.ll}.bc re=${ll%.ll}.re; [ -f "$re" ] && continue; [ -f "$bc" ] || { echo "no bc: $bc"; continue; }
  case $(basename $ll) in x86-*|arm32-*|mips32-*|ppc32-*) m=-m32 ;; *) m=-m64 ;; esac
  llvm-dis-18 "$bc" -o - | sed -E 's/@\.debug_line\b/@_debug_line/g; s/@"\.debug_line"/@"_debug_line"/g; s/@"\.L([^"]*)"/@"_L\1"/g; s/@\.L([A-Za-z0-9_$.]+)/@_L\1/g' \
    | llvm-as-18 -o "${bc%.bc}.refix.bc" && clang-18 $m -c -fno-inline -fno-pic -fno-pie "${bc%.bc}.refix.bc" -o "$re" 2>&1 | grep -v override-module
  echo "re-only rename: $re $( [ -f "$re" ] && echo ok || echo FAIL)"
done
echo "re count: $(find $D -name '*.re' | wc -l)  ll count: $(find $D -name '*.ll' ! -name '*.sanitized.ll' | wc -l)"
