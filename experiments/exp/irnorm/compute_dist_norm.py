"""Normalized-IR distances for the distance subset of an existing irsim pairs dir, at one level (R2, 2026-11-04).

Same pairs, texts, tokenization and metrics as compute_dist.py; only the text form changes:
  norm   = irnorm.normalize(text)                    (the agreed rules: names, IMM, out-of-body lines dropped)
  normkd = irnorm.normalize(text, keep_decls=True)   (variant: declare / global lines kept, renamed)
Per pair: edit (rapidfuzz normalized Levenshtein on whitespace tokens), jac (1 - multiset Jaccard), lenr.
Writes <out-dir>/dist_norm_<L>.parquet: pair, norm_edit, norm_jac, norm_lenr, normkd_edit, normkd_jac, normkd_lenr,
ntok_i, ntok_j (norm tokens), secs. Pairs missing a text at this level get nulls. Reads only; never writes into
--pairs-dir.

    IRSIM_TEXT=<R2-irsim text root> python compute_dist_norm.py --pairs-dir <run pairs dir> --out-dir <out> --level Oc
"""
import argparse
import multiprocessing
import os
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from irnorm import normalize  # noqa: E402

TEXT = os.environ.get("IRSIM_TEXT", "/scratch/user/irsim/text")
NORM, NORMKD = {}, {}


def read_texts(args):
    level, module, names_fids = args
    path = f"{TEXT}/{level}/{module}.parquet"
    if not os.path.exists(path):
        return []
    t = pq.read_table(path, columns=["function_name", "text"]).to_pydict()
    want = dict(names_fids)
    return [(want[n], normalize(x), normalize(x, keep_decls=True))
            for n, x in zip(t["function_name"], t["text"]) if n in want and x is not None]


def three(a, b):
    from rapidfuzz.distance import Levenshtein

    ca, cb = Counter(a), Counter(b)
    inter, union = sum((ca & cb).values()), sum((ca | cb).values())
    return (Levenshtein.normalized_distance(a, b), 1 - inter / max(union, 1),
            abs(np.log(max(len(a), 1) / max(len(b), 1))))


def work(chunk):
    out = []
    for pair, i, j in chunk:
        if i not in NORM or j not in NORM:
            out.append((pair,) + (None,) * 6 + (None, None, 0.0))
            continue
        t0 = time.time()
        a, b = NORM[i].split(), NORM[j].split()
        out.append((pair,) + three(a, b) + three(NORMKD[i].split(), NORMKD[j].split())
                   + (len(a), len(b), time.time() - t0))
    return out


def main():
    global NORM, NORMKD
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--level", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    L = args.level
    uni = pd.read_parquet(f"{args.pairs_dir}/universe.parquet", columns=["fid", "module", "function_name"])
    pairs = pd.read_parquet(f"{args.pairs_dir}/pairs_hash.parquet", columns=["pair", "i", "j", "dist"])
    pairs = pairs[pairs.dist].drop(columns="dist")
    need = np.unique(np.concatenate([pairs.i.to_numpy(), pairs.j.to_numpy()]))
    sub = uni.iloc[need]
    jobs = [(L, m, list(zip(g.function_name, g.fid))) for m, g in sub.groupby("module", observed=True)]
    print(f"{L}: {len(pairs):,} pairs, {len(need):,} functions in {len(jobs)} modules", flush=True)
    with multiprocessing.get_context("fork").Pool(min(args.workers, 96)) as pool:
        for part in pool.imap_unordered(read_texts, jobs, chunksize=4):
            for fid, n, nk in part:
                NORM[fid], NORMKD[fid] = n, nk
    print(f"{L}: read + normalized {len(NORM):,} texts  {time.time()-t0:.0f}s", flush=True)
    size = np.array([len(NORM.get(i, "")) + len(NORM.get(j, "")) for i, j in zip(pairs.i, pairs.j)])
    order = np.argsort(-size, kind="stable")
    triples = list(zip(pairs.pair.to_numpy()[order], pairs.i.to_numpy()[order], pairs.j.to_numpy()[order]))
    chunks = [triples[k:k + 32] for k in range(0, len(triples), 32)]
    rows = []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(work, chunks)):
            rows += part
            if k % 2000 == 0:
                print(f"  {len(rows):,}/{len(triples):,} pairs  {time.time()-t0:.0f}s", flush=True)
    cols = ["pair", "norm_edit", "norm_jac", "norm_lenr", "normkd_edit", "normkd_jac", "normkd_lenr",
            "ntok_i", "ntok_j", "secs"]
    df = pd.DataFrame(rows, columns=cols).sort_values("pair")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), f"{args.out_dir}/dist_norm_{L}.parquet")
    print(f"{L}: done {time.time()-t0:.0f}s; slowest pair {df.secs.max():.1f}s; missing {df.norm_edit.isna().sum()}",
          flush=True)


if __name__ == "__main__":
    main()
