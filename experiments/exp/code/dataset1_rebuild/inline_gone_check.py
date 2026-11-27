"""Is gcc inlining gone in the rebuilt C++ projects? Defined text functions (nm) at O0 and O2, and the share of O0
functions with no same-named function at O2, for the Talos release vs the rebuild (x64, gcc-9 and clang-9)."""
import subprocess
from pathlib import Path

TALOS = Path('/mnt/nas/Dataset-1')
NEW = Path.home() / 'Dataset-1-rebuild/builds/noinline_noclone'


def funcs(p):
    out = subprocess.run(['nm', '--defined-only', str(p)], capture_output=True, text=True).stdout
    return {l.split()[2] for l in out.splitlines() if len(l.split()) == 3 and l.split()[1] in 'Tt'}


print(f'{"binary":10} {"compiler":9} {"set":8} {"O0 funcs":>9} {"O2 funcs":>9} {"O0 funcs gone at O2":>20}')
for proj, binary in (('z3', 'z3'), ('nmap', 'nmap')):
    for comp in ('gcc-9', 'clang-9'):
        for name, o0, o2 in (('Talos', TALOS / proj / f'x64-{comp}-O0_{binary}', TALOS / proj / f'x64-{comp}-O2_{binary}'),
                             ('rebuild', NEW / proj / f'x64-{comp}-O0' / binary, NEW / proj / f'x64-{comp}-O2' / binary)):
            a, b = funcs(o0), funcs(o2)
            print(f'{binary:10} {comp:9} {name:8} {len(a):9,} {len(b):9,} {len(a - b) / len(a):20.1%}')
