"""Sample check of irnorm on coreutils O0 / Oc rell texts (local, CPU, <= 8 processes).

Pairs from 4 of the 16 rell shards (same shards at O0 and Oc, so the same builds):
  POS = same (program, function_name), different build (any arch / compiler / opt), sampled per anchor;
  NEG = different (program, function_name).
For each level: normalized token Levenshtein (rapidfuzz, whitespace tokens) on raw text (as stored), canon
(irsim_text.canon: locals renamed) and norm (irnorm.normalize); mean +- std, AUC = P(d_pos < d_neg).
Also: canon-identical pairs must stay identical after norm; how many pairs become identical only after norm;
one before / after example; normalization speed on the longest texts.
Writes sample_report.md next to this file.
"""
import multiprocessing as mp
import random
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, "/artifact/rell/workspace/data/stats/irsim/code")
from irsim_text import canon  # noqa: E402
from irnorm import normalize  # noqa: E402

ROOT = "/artifact/rell/workspace/data"
SHARDS = [0, 4, 8, 12]
N = 3000


def load(level):
    rows = {}
    for s in SHARDS:
        t = pq.read_table(f"{ROOT}/coreutils-{level}-rell/data/part-{s:05d}.parquet",
                          columns=["binary_name", "function_name", "text"]).to_pydict()
        for b, f, x in zip(t["binary_name"], t["function_name"], t["text"]):
            if x is not None and not b.split("/")[-1].startswith("ppc"):
                rows[(b, f)] = x
    return rows


def forms(x):
    return x.split(), canon(x).split(), normalize(x).split()


def dist(pair):
    a, b = pair
    fa, fb = forms(a), forms(b)
    return tuple(Levenshtein.normalized_distance(p, q) for p, q in zip(fa, fb)) + (
        canon(a) == canon(b), normalize(a) == normalize(b))


def auc(pos, neg):
    neg = np.sort(neg)
    lt = np.searchsorted(neg, pos, side="right")
    le = np.searchsorted(neg, pos, side="left")
    return float(((len(neg) - lt) + 0.5 * (lt - le)).mean() / len(neg))


def main():
    rnd = random.Random(42)
    o0, oc = load("O0"), load("Oc")
    keys = sorted(set(o0) & set(oc))
    prog = lambda k: (k[0].split("_", 1)[1], k[1])  # (program, function_name)
    groups = {}
    for k in keys:
        groups.setdefault(prog(k), []).append(k)
    multi = [g for g in groups.values() if len(g) > 1]
    pos = [tuple(rnd.sample(rnd.choice(multi), 2)) for _ in range(N)]
    neg = []
    while len(neg) < N:
        a, b = rnd.sample(keys, 2)
        if prog(a) != prog(b):
            neg.append((a, b))
    out = ["# irnorm sample check (coreutils, rell shards %s, non-ppc)\n" % SHARDS,
           f"{len(keys):,} functions at both O0 and Oc; {N} POS pairs (same program+function, other build), "
           f"{N} NEG pairs (different function). Normalized token Levenshtein, mean ± std; AUC = P(d_pos < d_neg).\n",
           "| level | form | POS | NEG | AUC |", "|---|---|---|---|---|"]
    with mp.get_context("fork").Pool(8) as pool:
        for level, texts in (("O0", o0), ("Oc", oc)):
            t0 = time.time()
            P = np.array(pool.map(dist, [(texts[a], texts[b]) for a, b in pos], chunksize=32), dtype=object)
            Q = np.array(pool.map(dist, [(texts[a], texts[b]) for a, b in neg], chunksize=32), dtype=object)
            for k, form in enumerate(("raw", "canon", "norm")):
                p, q = P[:, k].astype(float), Q[:, k].astype(float)
                out.append(f"| {level} | {form} | {p.mean():.3f} ± {p.std():.3f} | {q.mean():.3f} ± {q.std():.3f} | "
                           f"{auc(p, q):.3f} |")
            ce, ne = P[:, 3].astype(bool), P[:, 4].astype(bool)
            out.append(f"| {level} | identical POS pairs | canon {ce.sum()} | norm {ne.sum()} | "
                       f"canon-identical but not norm-identical: {(ce & ~ne).sum()} |")
            print(level, f"{time.time() - t0:.0f}s", flush=True)
    # example and speed
    k = next(k for k in keys if 25 < len(o0[k].split("\n")) < 45)
    out += ["\n## Example (O0, %s / %s)\n" % k, "Before (rell text):\n```", o0[k], "```", "After (irnorm):\n```",
            normalize(o0[k]), "```"]
    longest = sorted(oc.values(), key=len)[-20:]
    t0 = time.time()
    for x in longest:
        normalize(x)
    out.append(f"\nSpeed: 20 longest Oc texts ({sum(map(len, longest)) / 1e6:.1f} MB) normalized in "
               f"{time.time() - t0:.2f} s (one process).")
    open("sample_report.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out[:12]))


if __name__ == "__main__":
    main()
