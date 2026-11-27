# Dataset-1 rebuild without inlining (2026-11-02)

Why: the Talos Dataset-1 binaries were built with only `-fno-inline-functions`. That stops clang from inlining but not
gcc: in the C++ projects (z3, nmap) gcc still inlines callees (report §9). Decided with the user and their advisor on
2026-11-02: rebuild Dataset-1 with inlining fully off, regenerate everything, fix the lifter in parallel.

## Decisions (user, 2026-11-02)
- Compilers: Talos versions where still installable, nearest version otherwise; the hand-built ones are rebuilt.
- gcc flags: `-fno-inline -fno-inline-functions -fno-ipa-sra -fno-ipa-cp -fno-ipa-cp-clone -fno-reorder-blocks-and-partition -fno-ipa-icf`
  (no `-fno-ipa-icf` for gcc 4.8, which has no ICF). clang: `-fno-inline -fno-inline-functions`.
  Mode `noinline_noclone` of `build_cell.sh`; everything else in the Talos scripts is unchanged.
- Lifter fixes go on a branch from `origin/modernBERT-cluster` (what Cluster runs).

## Toolchains (probe_toolchains.txt)
| Talos | Here | Source |
|---|---|---|
| gcc 4.8.5 / 5.5.0 (x86, x64), gcc-4.8 aarch64, gcc-5 all arches | same | Ubuntu 18.04 packages, image `d1rebuild-bionic:1` |
| gcc 7.4.0 | 7.5.0 | 18.04 packages (nearest) |
| gcc-9 x86/x64: 9.0.1 prerelease (deleted jonathonf PPA) | 9.4.0 | ppa:ubuntu-toolchain-r/test (nearest) |
| gcc-9.1.0 arm32 / arm64 / mips32 | 9.1.0 | Ubuntu 19.04 packages, image `d1rebuild-disco:1` |
| gcc-4.8.5 arm-linux-gnueabi (soft-float), mips-linux, mips64-linux-gnuabi64 (hand-built) | 4.8.5, hand-built | `docker/crossbuild/build_cross.sh` (binutils 2.24, glibc 2.20, linux 3.17.2) |
| gcc-9.1.0 mips64 (hand-built) | 9.1.0, hand-built | `docker/crossbuild/build_cross.sh` (binutils 2.32, glibc 2.29, linux 4.19) |
| clang 3.5 / 5.0 / 7 / 9, lld-8 | same | 18.04 (+ xenial for clang-3.5) |

Sources: the 7 projects at the Talos commits/versions, `~/Dataset-1-rebuild/src/SOURCES.txt` (with sha256 / commit).

## Pilot (nmap 7.80, x64, gcc-9 / clang-9; `pilot_nmap*.sh`, `pilot_calls.py`)
Function counts and gcc clone symbols from the binaries (O0 -> O2):

| flags | compiler | functions O0 -> O2 | vanished | clone symbols at O2 | paired by name |
|---|---|---|---|---|---|
| talos (`-fno-inline-functions`) | gcc-9 | 12,834 -> 7,121 | 44% | 552 | 6,565 |
| `-fno-inline` added | gcc-9 | 12,834 -> 12,428 | 3% | 2,240 (1,816 `.isra`) | 10,181 |
| noinline_noclone | gcc-9 | 12,834 -> 12,378 | 3.6% | 0 | 12,371 |
| any | clang-9 | 12,534 -> 12,364 | 1.4% | 0 | 12,364 |

Calls (incl. tail-call jumps) of paired functions, O0 -> O2: noinline_noclone gcc 9.9% fewer, clang 8.9%.
Every gcc in both images accepts the noinline_noclone flags (`check_flags.sh`).

## Cell list (`make_cells.sh` -> `match_cells.py` -> `finalize_cells.py` -> `cells_final.tsv`)
- The Talos script loops, dry-run, give 1,577 cells; 1,531 of them are among the 1,544 released builds. The 46 others
  failed for Talos and were never released (e.g. clang-3.5 aarch64), so they are not built.
- 13 released builds no loop produces (built by hand by Talos): nmap clang 3.5 / 5.0 x64, nmap gcc-9 arm64 O0-O2.
  Added with the same script functions.
- Label audit of the 5,489 released binaries (`audit_talos_labels.py`: `file` + ELF `.comment`): 10 are mislabeled,
  all unrar. "arm64-clang-3.5" (5) are MIPS64 clang-9 binaries, "mips64-gcc-9" (5) are ARM32 clang-9 binaries.
  We build unrar mips64 gcc-9 correctly. unrar arm64 clang-3.5 is dropped: clang-3.5's aarch64 backend segfaults on
  any function with a call at -O0 (storeRegToStackSlot), as Talos noted for every other project. 1,539 cells.

## Fixes needed to reproduce the Talos environment
- Talos script trailing manual calls (deps scripts) and loops are cut; only function definitions are sourced.
- Hard-coded Talos paths remapped (`build_cell.sh`): hand-built toolchains -> /opt/cross/<name>; clamav deps -> /deps.
- unrar's makefile hard-codes `CXX=c++` and strips; Talos's binaries have the right arch and are not stripped, so the
  makefile assignments become `?=` and `STRIP=true`.
- `-fuse-ld=lld`: lld-4.0..8 installed like Talos, `ld.lld` -> lld-8.
- clamav deps (`build_clam_deps.sh`): zlib (gcc 4.8 -O0) and openssl (gcc 5 -O0) per arch, as Talos's trailing calls.
- Talos README patches: z3 `patch2.diff` removes the `-O3` that `mk_util.py` appends to CXXFLAGS (without it every z3
  cell is effectively -O3: first pass had identical O0/O1/O3 sizes; with it x64-gcc-9 O0/O3 = 35.29/30.25 MB vs Talos
  35.30/30.27 MB); its lp_solver.cpp hunk is already in the pinned commit, so hunks are applied forward and the -O3
  removal is asserted. clamav `configure.patch`.
- nmap `-D_FORTIFY_SOURCE=2`: removed exactly where Talos's binaries have no FORTIFY `*_chk` imports, i.e. every clang
  cell and every hand-built gcc (4.8 arm32/mips32/mips64, gcc-9 mips64); kept for packaged gcc (x64-gcc-7-O2: 18 `_chk`,
  same as Talos).
- Output paths: curl copies to `../builds`, clamav to `/media/data/builds_clamav{,_cross}/clamav` -> private ./builds.

- Hand-built gcc-9.1 mips64 runs in `d1rebuild-disco-cross:1` (19.04 + glibc 2.29 mips64 cross libs): the scripts link
  with `-L/usr/mips64-linux-gnuabi64/lib/` and the toolchain's libstdc++ needs GLIBC_2.29 (on 18.04 z3's C++ test fails).

## Result (2026-11-03 00:11)
All 1,539 cells built; `check_outputs.py`: 5,484 binaries, 0 problems (= the 5,489 released minus the 5 mislabeled
unrar arm64-clang-3.5). Output: `~/Dataset-1-rebuild/builds/noinline_noclone/<project>/<cell>/`.
Inlining check (`inline_gone_check.py`, x64, share of O0 functions with no same-named function at O2):
z3 gcc-9 Talos 7.9% -> rebuild 0.5% (clang-9 1.2% both); nmap gcc-9 Talos 20.2% -> rebuild 0.0% (clang-9 0.1% both).

## Full build
`build_all.sh`: locally (a z3 cell takes ~55 s at -j32 on the workstation; all cells ~8-9 h), then `check_outputs.py`
(every released binary exists and has the right ELF architecture).

## Layout
- `docker/bionic`, `docker/disco`: toolchain images; `docker/crossbuild`: hand-built cross toolchains.
- `build_cell.sh`: one cell = one Talos script function x version x opt level, in a private copy of the source tree.
- Data (not in git): `~/Dataset-1-rebuild/` (src, toolchains, pilot, builds).
