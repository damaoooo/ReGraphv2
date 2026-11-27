"""Compare a reference run on Cluster with the workstation reference output (same binary, same plan).
usage: compare_reference.py <reference/ncat_<phase>.jsonl> <out>/<phase>/<shard>.jsonl    exit 0 = identical code"""
import json
import sys

ref = {json.loads(l)['i']: json.loads(l) for l in open(sys.argv[1]) if l.strip()}
got = {json.loads(l)['i']: json.loads(l) for l in open(sys.argv[2]) if l.strip()}
diff = [i for i in ref if ref[i].get('code') != got.get(i, {}).get('code')]
print(f'{len(ref)} functions compared, {len(diff)} differ, failed here {sum("failed" in r for r in got.values())}')
for i in diff[:5]:
    print(' differs:', i, ref[i]['fva'])
sys.exit(1 if diff or set(ref) != set(got) else 0)
