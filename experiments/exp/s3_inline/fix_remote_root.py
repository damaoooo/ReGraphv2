"""exp_inline baseline scripts: every remote path /data/rell-baselines -> /data/rell-baselines-inline and every
container name rell-<...> -> rell-inline-<...>, in ALL scripts (train, test, pull, asm2vec), never the main root.
Idempotent. usage: fix_remote_root.py <exp_inline/baselines/scripts>"""
import re, sys
from pathlib import Path
for p in sorted(Path(sys.argv[1]).iterdir()):
    if not p.is_file():
        continue
    s = p.read_text()
    t = re.sub(r'/data/rell-baselines(?!-inline)', '/data/rell-baselines-inline', s)
    t = re.sub(r'--name rell-(?!inline-)', '--name rell-inline-', t)
    if t != s:
        p.write_text(t); print('fixed', p.name)
