#!/usr/bin/env bash
# clamav's per-arch zlib and openssl installs (Talos: automate_all_for_clamav.sh / automate_all_for_clam.sh, whose
# trailing manual calls show zlib built with gcc 4.8 -O0 and openssl with gcc 5 -O0). x64 clamav uses the system
# libraries. Installs land in ~/Dataset-1-rebuild/deps/{zlib,openssl}/<arch> (= /deps/... in the build containers).
# Same flag set as the dataset (noinline_noclone); clamav links these dynamically, so they do not enter its binaries.
set -uo pipefail
R=/artifact/rell/workspace/exp/code/dataset1_rebuild
T="/artifact/rell/baseline/binary_function_similarity/Binaries/Compilation scripts"
D=$HOME/Dataset-1-rebuild
mkdir -p "$D/deps/zlib" "$D/deps/openssl" "$D/deps/logs"
{
  for fv in "do_gcc_x86 4.8" "do_gcc_arm_48_32 4.8" "do_gcc_arm_64 4.8" "do_gcc_mips_48_32 4.8" "do_gcc_mips_48_64 4.8"; do
    echo "zlib automate_all_for_clamav.sh $fv"
  done
  for fv in "do_gcc_x86 5" "do_gcc_arm_32 5" "do_gcc_arm_64 5" "do_gcc_mips_32 5" "do_gcc_mips_64 5"; do
    echo "openssl automate_all_for_clam.sh $fv"
  done
} | xargs -P 1 -L 1 bash -c 'docker run --rm -e JOBS=24 -e SCRIPT=$1 \
    -v "'"$T"'":/talos:ro -v "'"$R"'":/rebuild:ro -v "'"$D"'/src":/src:ro -v "'"$D"'/deps":/deps \
    d1rebuild-bionic-cross:1 bash /rebuild/build_cell.sh $0 $2 $3 0 noinline_noclone /src/$0 /deps' 2>&1 | tee "$D/deps/run.log"
ls "$D"/deps/zlib "$D"/deps/openssl
