"""Check irnorm against reference/reference.jsonl (made on the workstation). Prints 'N/N match' and exits 1 on any
mismatch. Run before the real job: python check_reference.py"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from irnorm import normalize  # noqa: E402

h = lambda s: hashlib.sha256(s.encode()).hexdigest()
rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference/reference.jsonl"))]
ok = sum(h(normalize(r["text"])) == r["norm_sha256"] and h(normalize(r["text"], keep_decls=True)) == r["normkd_sha256"]
         for r in rows)
print(f"{ok}/{len(rows)} match")
sys.exit(0 if ok == len(rows) else 1)
