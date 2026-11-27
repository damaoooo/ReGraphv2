"""Final cell list for the rebuild: the Talos script cells that exist in the released Dataset-1 (cells.tsv from
match_cells.py) plus the 13 released builds no script loop produces, with the container image each cell needs.

The 13 extra cells, built by Talos outside the script loops (the functions exist in the scripts):
  nmap clang 3.5 / 5.0 x64, O0-O3 and Os  -> automate_all.sh do_clang_x64
  nmap gcc 9 arm64 O0 / O1 / O2           -> automate_cross_gcc_9.sh do_gcc_arm_64 (its loop only runs O3 and Os)
Image: Ubuntu 19.04 (d1rebuild-disco:1) for the packaged gcc-9.1 cross compilers (automate_cross_gcc_9.sh, arm32 /
arm64 / mips32); everything else d1rebuild-bionic-cross:1 (18.04 packages + hand-built toolchains).
Output: cells_final.tsv  project script function version opt arch compiler image
"""
from pathlib import Path

import pandas as pd

H = Path(__file__).resolve().parent
c = pd.read_csv(H / 'cells.tsv', sep='\t', dtype=str)
extra = [('nmap', 'automate_all.sh', 'do_clang_x64', v, o, 'x64', 'clang') for v in ('3.5', '5.0') for o in ('O0', 'O1', 'O2', 'O3', 'Os')]
extra += [('nmap', 'automate_cross_gcc_9.sh', 'do_gcc_arm_64', '9', o, 'arm64', 'gcc') for o in ('O0', 'O1', 'O2')]
c = pd.concat([c, pd.DataFrame(extra, columns=c.columns)], ignore_index=True)
# Talos's released "unrar arm64-clang-3.5" binaries are mislabeled MIPS64 clang-9 builds (audit_talos_labels.py);
# clang-3.5's aarch64 backend crashes on any function with a call at -O0 (Talos discarded this cell for every other
# project, "aarch64 fails (segfaults with clang 3.5)"). Not rebuilt.
c = c[~((c.project == 'unrar') & (c.arch == 'arm64') & (c.compiler == 'clang') & (c.version == '3.5'))]
c['image'] = 'd1rebuild-bionic-cross:1'
c.loc[(c.script == 'automate_cross_gcc_9.sh') & (c.arch != 'mips64'), 'image'] = 'd1rebuild-disco:1'
# hand-built gcc-9.1 mips64: Ubuntu 19.04 with glibc 2.29 mips64 cross libs, as Talos (the scripts link with
# -L/usr/mips64-linux-gnuabi64/lib/ and the toolchain's libstdc++ needs GLIBC_2.29)
c.loc[(c.compiler == 'gcc') & (c.version == '9') & (c.arch == 'mips64'), 'image'] = 'd1rebuild-disco-cross:1'
assert not c.duplicated(['project', 'arch', 'compiler', 'version', 'opt']).any()
c.to_csv(H / 'cells_final.tsv', sep='\t', index=False)
print(len(c), 'cells')
print(c.groupby(['image', 'compiler', 'version']).size().to_string())
