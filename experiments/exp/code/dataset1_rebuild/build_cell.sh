#!/usr/bin/env bash
# Build one Dataset-1 cell with the Talos compilation script, unchanged except for the inlining flags.
# usage (inside the toolchain container): build_cell.sh <project> <function> <version> <opt> <flags> <src> <out>
#   function  Talos script function, e.g. do_gcc_x64, do_clang_arm_32, do_gcc_mips_48_64
#   flags     talos   = the original flags (-fno-inline-functions only)
#             noinline = every -fno-inline-functions becomes "-fno-inline -fno-inline-functions"
#   src       pristine source tree (copied to a private build dir, so cells can run in parallel)
#   out       output root; binaries land in <out>/<project>/<cell>/, the full build log in <out>/logs/
# The Talos script's top-level loops are dropped; only its function definitions are sourced. Its "make -j N" becomes
# "make -j $JOBS" (default 8).
set -euo pipefail
proj=$1 fn=$2 ver=$3 opt=$4 flags=$5 src=$6 out=$7
TALOS=${TALOS:-/talos/library_compilation}
JOBS=${JOBS:-8}
script=$TALOS/$proj/${SCRIPT:-automate_all.sh}
work=$(mktemp -d "${TMPDIR:-/tmp}/d1_${proj}_XXXX")
trap 'rm -rf "$work"' EXIT
cp -a "$src/." "$work/"
mkdir -p "$work/builds" "$out/logs"
lib=$work/.talos_lib.sh
# keep everything up to the first top-level loop; apply the flag change and the parallelism
awk '/^(for |do_[A-Za-z0-9_]+ |exit)/{exit} {print}' "$script" > "$lib"
sed -i -E "s/make -j ?[0-9]+/make -j $JOBS/" "$lib"
# Talos machine paths -> ours: hand-built toolchains in /opt/cross/<name> (docker/crossbuild), clamav's per-arch openssl
# and zlib installs (automate_all_for_clam*.sh) in /deps/<lib>/<arch>
sed -i -E \
  -e 's#/mnt/hgfs/first_training_dataset/gcc-4\.8\.5_(arm|mips64|mips)/install_dir#/opt/cross/gcc485-\1#g' \
  -e 's#/home/dockeruser/gcc-9_mips64/gcc-4\.8\.5_mips64/install_dir#/opt/cross/gcc91-mips64#g' \
  -e 's#/home/dockeruser/gcc-9_mips64/install_dir#/opt/cross/gcc91-mips64#g' \
  -e 's#/mnt/hgfs/first_training_dataset/(openssl|zlib)/(openssl|zlib)/installs#/deps/\1#g' "$lib"
# Talos output locations -> the private ./builds: curl copies to ../builds/<cell>, clamav to /media/data/builds_clamav/clamav
sed -i -E -e 's#\.\./builds/#./builds/#g' -e "s#/media/data/builds_clamav[a-z_]*/clamav#$work/builds#g" "$lib"
if [ "$flags" = noinline ]; then
  sed -i 's/-fno-inline-functions/-fno-inline -fno-inline-functions/g' "$lib"
elif [ "$flags" = noinline_noclone ]; then
  # gcc only: also no IPA function clones / splits that rename or reshape a function across optimization levels
  # (.isra = IPA-SRA, .constprop = IPA-CP cloning, .cold = hot/cold splitting, ICF = identical code folding, gcc >= 5).
  # $D1_EXTRA is expanded when the Talos function exports CFLAGS, so it can depend on compiler and version.
  sed -i 's/-fno-inline-functions/-fno-inline -fno-inline-functions $D1_EXTRA/g' "$lib"
  case $fn in
    do_gcc*) export D1_EXTRA="-fno-ipa-sra -fno-ipa-cp -fno-ipa-cp-clone -fno-reorder-blocks-and-partition"
             [ "$ver" != 4.8 ] && D1_EXTRA="$D1_EXTRA -fno-ipa-icf" ;;
    *)       export D1_EXTRA="" ;;
  esac
elif [ "$flags" = inline ]; then
  # inline ablation (2026-11-12): compiler defaults, i.e. also Talos's own -fno-inline-functions removed; inlining, IPA
  # clones and ICF all on. Everything else (patches, FORTIFY rule, unrar makefile, lld) stays as in noinline_noclone.
  sed -i 's/ *-fno-inline-functions//g' "$lib"
elif [ "$flags" != talos ]; then
  echo "unknown flags: $flags" >&2; exit 2
fi
cd "$work"
# unrar 5.5.3's makefile hard-codes CXX=c++ / CXXFLAGS=-O2 and strips the binary. Talos's binaries have the right
# architecture and are not stripped, i.e. their makefile took the compiler and flags from the environment and did not
# strip (README: "the Makefile for unrar can be found [in pmachapman/unrar]"). Same effect here:
if [ "$proj" = unrar ]; then
  sed -i -E -e 's/^(CXX|CXXFLAGS|LIBFLAGS|DEFINES|AR|LDFLAGS)=/\1?=/' -e 's/^STRIP=strip/STRIP=true/' makefile
fi
# Talos README Step 3.2 patches. z3: patch.diff (missing template instantiations) and patch2.diff (drops the -O3 that
# mk_util.py appends to CXXFLAGS, so the -O level of the cell is the one used). clamav: configure.patch (--with-zlib).
apply_talos_patch() {  # skip a patch whose changes the pinned source already contains
  if patch -p1 -R -s -f --dry-run < "$1" >/dev/null 2>&1; then echo "patch already in source: $1"; return 0; fi
  patch -p1 -s -f < "$1" || { echo "patch failed: $1" >&2; exit 4; }
}
if [ "$proj" = z3 ]; then
  # both patches carry the lp_solver.cpp instantiation hunk the pinned commit already has: apply forward (-N), drop
  # rejects of already-present hunks, then require that mk_util.py no longer appends -O3
  patch -p1 -N -s -f -r - < "$TALOS/z3/patch.diff" >/dev/null 2>&1 || true
  patch -p1 -N -s -f -r - < "$TALOS/z3/patch2.diff" >/dev/null 2>&1 || true
  if grep -q "CXXFLAGS     = '%s -O3' % CXXFLAGS" scripts/mk_util.py; then echo "z3: -O3 still appended" >&2; exit 4; fi
fi
if [ "$proj" = clamav ]; then
  apply_talos_patch "$TALOS/clamav/configure.patch"
fi
# nmap: Talos removed -D_FORTIFY_SOURCE=2 ("produces errors for -O1 and onwards on certain configurations"). The released
# binaries show FORTIFY (*_chk imports) for every packaged-gcc cell and none for every clang cell and every hand-built
# gcc (4.8 arm32/mips32/mips64, gcc-9 mips64), so it is removed exactly there.
if [ "$proj" = nmap ]; then
  case $fn in
    do_clang_*|do_gcc_*_48_*|do_gcc_mips_9_64)
      grep -rl --include=Makefile.in -e '-D_FORTIFY_SOURCE=2' . | xargs -r sed -i 's/ *-D_FORTIFY_SOURCE=2//' ;;
  esac
fi
log=$out/logs/${proj}_${fn}_${ver}_O${opt}_${flags}.log
set +e
( set -x; source "$lib"; "$fn" "$ver" "$opt" ) > "$log" 2>&1
rc=$?
set -e
cells=$(ls builds 2>/dev/null || true)
for c in $cells; do
  mkdir -p "$out/$proj/$c"
  cp -a "builds/$c/." "$out/$proj/$c/"
done
echo "$proj $fn $ver O$opt $flags rc=$rc cells=[${cells}] log=$log"
