"""Recover the Oc opcode vocabulary: all 148 Oc opcodes are in it, so only the order of exact-count ties is unknown
(Counter.most_common keeps first-seen order, which followed pve's directory listing order). Count the opcodes once, then
try every order of the tie groups until json.dumps(vocab) has the sha256 recorded in preprocessing_complete.json.
usage: vocab_ties.py <original|Oc> <out dir>
"""
import hashlib
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

v, out = sys.argv[1], Path(sys.argv[2])
want = json.load(open(f'/artifact/rell/workspace/exp/baselines/pool/dataset1/{v}/preprocessing_complete.json'))['vocabulary_sha256']
cnt = Counter()
for f in sorted((out / 'vocabulary_inputs').glob('*.json')):
    jj = json.load(open(f))
    d = jj[list(jj)[0]]
    d.pop('arch', None)
    for fn in d.values():
        for bb in fn['basic_blocks'].values():
            cnt.update(bb['bb_mnems'])
items = sorted(cnt.items(), key=lambda kv: -kv[1])[:200]
groups = [list(g) for _, g in itertools.groupby(items, key=lambda kv: kv[1])]
ties = [g for g in groups if len(g) > 1]
space = math.prod(math.factorial(len(g)) for g in ties)
print('opcodes', len(cnt), 'in vocab', len(items), 'tie groups', [(g[0][1], len(g)) for g in ties], 'orders', space, flush=True)
assert space <= 50_000_000
for perm in itertools.product(*[itertools.permutations(g) for g in ties]):
    it = iter(perm)
    seq = []
    for g in groups:
        seq.extend(next(it) if len(g) > 1 else g)
    text = json.dumps({op: i for i, (op, _) in enumerate(seq)})
    if hashlib.sha256(text.encode()).hexdigest() == want:
        (out / 'opcodes_dict.json').write_text(text)
        print('MATCH', want, flush=True)
        break
else:
    print('NO MATCH', flush=True)
