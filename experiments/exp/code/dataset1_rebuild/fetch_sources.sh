#!/usr/bin/env bash
# Sources of the 7 Dataset-1 projects at exactly the versions/commits in the Talos README (Compilation scripts/README.md, Step 3.1).
# Output: ~/Dataset-1-rebuild/src/<project>/ (pristine; builds copy from here) and src/SOURCES.txt with versions and sha256.
set -euo pipefail
S=${1:-$HOME/Dataset-1-rebuild/src}
mkdir -p "$S"
cd "$S"
fetch_tar() {  # name url
  [ -d "$1" ] && return
  wget -q -O "$1.tar" "$2"
  mkdir "$1" && tar -xf "$1.tar" -C "$1" --strip-components=1
  echo "$1 $2 sha256=$(sha256sum "$1.tar" | cut -d' ' -f1)" >> SOURCES.txt
}
fetch_git() {  # name repo commit
  [ -d "$1" ] && return
  git clone -q "$2" "$1"
  git -C "$1" checkout -q "$3"
  echo "$1 $2 commit=$(git -C "$1" rev-parse HEAD)" >> SOURCES.txt
}
fetch_tar unrar https://www.rarlab.com/rar/unrarsrc-5.5.3.tar.gz
fetch_tar nmap https://nmap.org/dist/nmap-7.80.tar.bz2
fetch_git zlib https://github.com/madler/zlib cacf7f1d4e3d44d871b605da3b647f07d718623f
fetch_git curl https://github.com/curl/curl d81dbae19f8876ad472e445d89760970c79cceaa
fetch_git openssl https://github.com/openssl/openssl.git 187753e09ceab4c85a0041844e749658e8f712d3
fetch_git z3 https://github.com/Z3Prover/z3 0b486d26daea05f918643a9d277f12027f0bc2f6
fetch_git clamav https://github.com/Cisco-Talos/clamav-devel.git ee5a160840309eb933e73f4268a1e67f9e77961d
echo "fetched $(date +%T)"
cat SOURCES.txt
