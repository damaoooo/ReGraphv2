"""S12: normalized-IR (normkd) edit distance, OpenSSL 3.0.0-dev (Oc training set) vs 1.0.2d (vuln queries), for the
9 CVE functions that also occur in training (SRP_VBASE_get_by_user does not).

Texts: Oc IR as ReLL reads it. Training = Dataset-1-Oc-rell/train_final_set `text` (build_rell_text.py copies the
corpus_text.py text unchanged); vuln = rell/corpus (corpus_text.py on the vuln Oc .bc), i.e. the same text form.
Training rows: every row named like one of the 9 functions, in any training binary (openssl's libcrypto.so.3 / fips.so /
legacy.so ... and OpenSSL copies linked into other projects); the per-binary counts are recorded.
normkd = irnorm.normalize(text, keep_decls=True); distance = rapidfuzz normalized Levenshtein on whitespace tokens
(stats-irsim-norm compute_dist_norm.py).
Pair groups (mean ± std, median, n):
  q_q_same_fn            1.0.2d query f between the 4 query architectures
  q_target_same_fn       1.0.2d query f vs firmware f (TP-Link 1.0.2d, NETGEAR 1.0.2h) - the true search pairs
  cross_version_same_fn  1.0.2d query f vs every 3.0.0-dev training copy of f
  cross_version_diff_fn  1.0.2d query f vs 3.0.0-dev training copies of the other 8 functions
  diff_fn_random         1.0.2d query f vs 1,000 random other training functions (seed 0)
Nearest neighbour: for every query x target search, the closest training copy of f vs the true target.
Writes scores/irdist_vuln.json.
"""
import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk

sys.path.append('/artifact/rell/workspace/exp/irnorm/.venv/lib/python3.13/site-packages')  # rapidfuzz only (same Python 3.13)
from rapidfuzz.distance import Levenshtein  # noqa: E402

sys.path.insert(0, '/artifact/rell/workspace/data/stats-irsim-norm/code')
from irnorm import normalize  # noqa: E402

V = Path('/artifact/rell/workspace/exp/vuln')
FUNCS = ['BN_bn2dec', 'BN_dec2bn', 'BN_hex2bn', 'CMS_decrypt', 'EVP_EncodeUpdate', 'EVP_EncryptUpdate', 'MDC2_Update',
         'PKCS7_dataDecode', 'X509_NAME_oneline']
QB = {'x86': 'openssl_1.0.2d_x86', 'x64': 'openssl_1.0.2d_x64', 'arm32': 'openssl_1.0.2d_arm32', 'mips32': 'openssl_1.0.2d_mips32'}
TB = {'NETGEAR': 'NETGEAR_R7000_1.0.2h_arm32', 'TP-Link': 'TP-Link_Deco-M4_1.0.2d_mips32'}
TFUN = {'NETGEAR': {'BN_bn2dec', 'CMS_decrypt', 'MDC2_Update', 'PKCS7_dataDecode'}, 'TP-Link': set(FUNCS) - {'MDC2_Update'}}


def toks(t):
    return normalize(t, keep_decls=True).split()


def d(a, b):
    return Levenshtein.normalized_distance(a, b)


def stats(x):
    x = np.asarray(x, dtype=float)
    if not len(x):
        return {'n': 0, 'mean': None, 'std': None, 'median': None}
    return {'n': int(len(x)), 'mean': float(x.mean()), 'std': float(x.std()), 'median': float(np.median(x))}


corp = {}
for p in (V / 'rell/corpus').rglob('*.parquet'):
    t = pd.read_parquet(p)
    corp[p.name.removesuffix('.parquet').removeprefix('libcrypto.so.1.0.0_')] = dict(zip(t.function_name, t.text))
vq = {(a, f): toks(corp[b][f]) for a, b in QB.items() for f in FUNCS if f in corp[b]}
vt = {(k, f): toks(corp[b][f]) for k, b in TB.items() for f in FUNCS if f in corp[b]}
pool = load_from_disk('/artifact/rell/workspace/data/Dataset-1-Oc-rell/train_final_set/train_dataset_pool')
names = pool['function_name']
want = set(FUNCS)
hit = [i for i, n in enumerate(names) if n in want]
rng = random.Random(0)
others_idx = rng.sample([i for i, n in enumerate(names) if n not in want], 1000)
sub = pool.select(hit)
train = {f: [] for f in FUNCS}
per_bin = Counter()
for n, b, t in zip(sub['function_name'], sub['binary_name'], sub['text']):
    train[n].append((b, toks(t)))
    per_bin[b.split('/')[1] + ':' + b.split('/')[-1].split('_', 1)[-1]] += 1
rand = [toks(t) for t in pool.select(others_idx)['text']]
res = {'training_rows_per_fn': {f: len(v) for f, v in train.items()}, 'training_rows_total': len(hit),
       'training_rows_per_project_binary': dict(per_bin.most_common()),
       'vuln_query_present': {f: [a for a in QB if (a, f) in vq] for f in FUNCS},
       'vuln_target_present': {f: [k for k in TB if (k, f) in vt] for f in FUNCS}}
G = ['q_q_same_fn', 'q_target_same_fn', 'cross_version_same_fn', 'cross_version_diff_fn', 'diff_fn_random']
groups = {g: [] for g in G}
per_fn, nn = {}, []
for f in FUNCS:
    q = {a: vq[(a, f)] for a in QB if (a, f) in vq}
    v = {g: [] for g in G}
    v['q_q_same_fn'] = [d(x, y) for x, y in combinations(q.values(), 2)]
    v['q_target_same_fn'] = [d(x, vt[(k, f)]) for x in q.values() for k in TB if (k, f) in vt and f in TFUN[k]]
    v['cross_version_same_fn'] = [d(x, y) for x in q.values() for _, y in train[f]]
    v['cross_version_diff_fn'] = [d(x, y) for x in q.values() for g in FUNCS if g != f for _, y in train[g]]
    v['diff_fn_random'] = [d(x, y) for x in q.values() for y in rand]
    for g in G:
        groups[g] += v[g]
    per_fn[f] = {g: stats(v[g]) for g in G}
    for a, x in q.items():
        dt = [d(x, y) for _, y in train[f]]
        if not dt:
            continue
        j = int(np.argmin(dt))
        for k in TB:
            if (k, f) in vt and f in TFUN[k]:
                nn.append({'function': f, 'qarch': a, 'target': k, 'nearest_training': dt[j],
                           'nearest_training_binary': train[f][j][0], 'true_target': d(x, vt[(k, f)])})
res['groups'] = {g: stats(v) for g, v in groups.items()}
res['per_function'] = per_fn
nnd = pd.DataFrame(nn)
res['nearest_neighbour'] = {
    'searches': len(nnd), 'nearest_training': stats(nnd.nearest_training), 'true_target': stats(nnd.true_target),
    'training_copy_closer_than_true_target': int((nnd.nearest_training < nnd.true_target).sum()),
    'min_nearest_training': float(nnd.nearest_training.min()),
    'rows': nnd.to_dict('records')}
(V / 'scores/irdist_vuln.json').write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ['training_rows_total', 'training_rows_per_fn', 'training_rows_per_project_binary', 'groups']}, indent=1))
print(json.dumps({k: v for k, v in res['nearest_neighbour'].items() if k != 'rows'}, indent=1))
print(nnd.sort_values('nearest_training').head(8).to_string())
