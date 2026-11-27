"""S12: Dataset-Vulnerability metrics from the per-method sims.npz files (scores/<arm>/<method>/sims.npz).

Rank of a search = 1 + number of candidates scoring strictly higher than the true target (ties count for the
target), as's score_candidates.py / score.py. Per cell (target x query arch): MRR@10 = mean over the cell's
searches of 1/rank if rank <= 10 else 0; T1 / T50 = searches with rank 1 / <= 50; AvgMRR = mean of the 8 cells.
Two tables:
  main  - searches valid for every (method, arm) listed (since the c25aced lift: all 52; fewer is reported as a BUG),
          candidates present for every (method, arm) (common pool per target).
  all52 - each (method, arm) with its own candidates; denominator 52; a search the method/arm cannot run would count
          as a miss (kept as a cross-check of the common-pool restriction).
Writes scores/metrics_vuln.json and prints both tables.
usage: rank_vuln.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

V = Path('/artifact/rell/workspace/exp/vuln')
METHODS = [  # (label, method dir, arms)
    ('GMN', 'gmn', ['original', 'Oc']), ('GNN-s2v', 's2v', ['original', 'Oc']), ('Asm2vec', 'asm2vec', ['original', 'Oc']),
    ('Catalog1', 'catalog1', ['original', 'Oc']), ('FSS', 'fss', ['original', 'Oc']), ('CLAP', 'clap', ['original', 'Oc']),
    ('DEJINA', 'dejina', ['original', 'Oc']), ('Qwen3-Emb-0.6B asm', 'qwen_06b_asm', ['original', 'Oc']),
    ('Qwen3-Emb-4B asm', 'qwen_4b_asm', ['original', 'Oc']), ('HermesSim', 'hermes', ['original', 'Oc']),
    ('Qwen3-Emb-0.6B Oc IR', 'qwen_06b_ir', ['Oc']), ('Qwen3-Emb-4B Oc IR', 'qwen_4b_ir', ['Oc']), ('ReLL', 'rell', ['Oc']),
]
TARGETS = ['NETGEAR_R7000', 'TP-Link_Deco-M4']
ARCHS = ['x86', 'x64', 'arm32', 'mips32']


def load(arm, m):
    p = V / 'scores' / arm / m / 'sims.npz'
    if not p.exists():
        return None
    z = np.load(p)
    out = {}
    for k in z.files:
        if k.endswith('|rows'):
            key = k[:-5]
            out[key] = (z[k], z[key + '|scores'])
    return out


def rank(rows, scores, true_row, allowed=None):
    if allowed is not None:
        keep = np.isin(rows, allowed)
        rows, scores = rows[keep], scores[keep]
    hit = np.where(rows == true_row)[0]
    if len(hit) != 1:
        return None
    t = scores[hit[0]]
    return int(1 + np.sum(np.delete(scores, hit[0]) > t))


def table(ranks, searches):
    """ranks: {search key: rank or None}; searches: DataFrame of the searches counted (denominator)."""
    cells, t1, t50 = {}, 0, 0
    for t in TARGETS:
        for a in ARCHS:
            s = searches[(searches.target == t) & (searches.qarch == a)]
            rr = []
            for x in s.itertuples():
                r = ranks.get(f'{x.target}|{x.qarch}|{x.func_name}')
                rr.append(1 / r if r is not None and r <= 10 else 0.0)
                t1 += r == 1
                t50 += r is not None and r <= 50
            cells[f'{t}|{a}'] = float(np.mean(rr)) if rr else None
    vals = [v for v in cells.values() if v is not None]
    return {'cells': cells, 'T1': int(t1), 'T50': int(t50), 'n': len(searches), 'AvgMRR': float(np.mean(vals))}


def main():
    rows = pd.read_csv(V / 'pool/rows.csv', keep_default_na=False)
    searches = pd.read_csv(V / 'pool/searches.csv')
    truth = {(r.target, r.func_name): r.row for r in rows[rows.role == 'candidate'].itertuples()}
    sims = {(lab, arm): load(arm, m) for lab, m, arms in METHODS for arm in arms}
    present = {k: v for k, v in sims.items() if v is not None}
    missing_methods = sorted(f'{a}:{b}' for (a, b), v in sims.items() if v is None)
    # common pool per target: candidates every present (method, arm) has, judged from any of its searches
    common = {}
    for t in TARGETS:
        sets = []
        for v in present.values():
            cs = [set(r.tolist()) for k, (r, _) in v.items() if k.startswith(t + '|')]
            sets.append(set.union(*cs) if cs else set())
        common[t] = np.array(sorted(set.intersection(*sets)))
    valid = []
    for s in searches.itertuples():
        key = f'{s.target}|{s.qarch}|{s.func_name}'
        tr = truth[(s.target, s.func_name)]
        ok = tr in set(common[s.target].tolist()) and all(key in v for v in present.values())
        valid.append(ok)
    searches['valid_all'] = valid
    main_s = searches[searches.valid_all]
    res = {'common_pool': {t: len(c) for t, c in common.items()}, 'main_searches': len(main_s),
           'invalid_searches': searches[~searches.valid_all][['target', 'qarch', 'func_name']].to_dict('records'),
           'methods_missing': missing_methods, 'main': {}, 'all52': {}, 'ranks': {}}
    for (lab, arm), v in present.items():
        rk_main, rk_all = {}, {}
        for s in searches.itertuples():
            key = f'{s.target}|{s.qarch}|{s.func_name}'
            tr = truth[(s.target, s.func_name)]
            if key in v:
                r, sc = v[key]
                rk_all[key] = rank(r, sc, tr)
                if s.valid_all:
                    rk_main[key] = rank(r, sc, tr, common[s.target])
            else:
                rk_all[key] = None
        res['main'][f'{lab}|{arm}'] = table(rk_main, main_s)
        res['all52'][f'{lab}|{arm}'] = table(rk_all, searches)
        res['ranks'][f'{lab}|{arm}'] = {'main': rk_main, 'all52': rk_all}
    (V / 'scores/metrics_vuln.json').write_text(json.dumps(res, indent=1))
    for name in ['main', 'all52']:
        print(f'\n== {name}  (searches {res["main_searches"] if name == "main" else 52}; common pool {res["common_pool"]})')
        print('method|arm'.ljust(34), ' '.join(f'{t[:2]}-{a}'.rjust(9) for t in TARGETS for a in ARCHS), '  T1  T50  AvgMRR')
        for k, r in res[name].items():
            print(k.ljust(34), ' '.join(f'{r["cells"][f"{t}|{a}"]:9.2f}' for t in TARGETS for a in ARCHS),
                  f'{r["T1"]:4d} {r["T50"]:4d}  {r["AvgMRR"]:.3f}')
    print('\nmissing methods:', missing_methods)
    if res['main_searches'] != len(searches) or missing_methods:
        print('BUG: not every search is valid for every method / arm:', res['invalid_searches'])


if __name__ == '__main__':
    main()
