"""Mean +- std table of the normalized-IR edit distance for one dataset (R2, 2026-11-04).

Kinds and their source run (pairs and NEG of the same run are used for the AUC):
  XA, XC          from the v2 run (stats-irsim-v2: XA = ISA differs, bits same; XC = gcc<->clang, opt same)
  XO, XM (, XV)   from the R2 run (stats/irsim)
Cells: mean ± std of the normalized token edit distance (0-1), n, median, AUC = P(d_pos < d_neg) vs the NEG pairs
of the same run; NEG columns (different functions) from both runs. Forms: norm (main) and normkd (variant).
Writes <out>/summary_norm.md and <out>/table_norm.json.

    python summarize_norm.py --v1-pairs <R2 run pairs dir> --v1-dist <out of compute_dist_norm on v1> \
        --v2-pairs <v2 run pairs dir> --v2-dist <out on v2> --out <dir> --dataset Dataset-1 [--levels O0,Oc,...]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

LEVELS = "O0,O1,O2,O3,Os,Oz,Oc"
FORMS = [("norm_edit", "norm (agreed rules)"), ("normkd_edit", "normkd (declare lines kept)")]


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.sort(np.asarray(neg, float))
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    lt = np.searchsorted(neg, pos, side="right")
    le = np.searchsorted(neg, pos, side="left")
    return float(((len(neg) - lt) + 0.5 * (lt - le)).mean() / len(neg))


def load(pairs_dir, dist_dir, L):
    path = f"{dist_dir}/dist_norm_{L}.parquet"
    if not os.path.exists(path):
        return None
    p = pd.read_parquet(f"{pairs_dir}/pairs_hash.parquet", columns=["pair", "kind", "dist"])
    return p[p.dist].merge(pd.read_parquet(path), on="pair", how="left")


def stats(v, neg):
    v = v.astype(float).dropna()
    return {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std(ddof=0)), "median": float(v.median()),
            "auc": auc(v, neg) if neg is not None else None}


def main():
    ap = argparse.ArgumentParser()
    for k in ("v1-pairs", "v1-dist", "v2-pairs", "v2-dist", "out", "dataset"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--levels", default=LEVELS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    table = {}
    for L in a.levels.split(","):
        v1, v2 = load(a.v1_pairs, a.v1_dist, L), load(a.v2_pairs, a.v2_dist, L)
        if v1 is None or v2 is None:
            continue
        for col, _ in FORMS:
            n1 = v1.loc[v1.kind == "NEG", col].astype(float).dropna().to_numpy()
            n2 = v2.loc[v2.kind == "NEG", col].astype(float).dropna().to_numpy()
            cell = {}
            for k, df, neg in (("XA", v2, n2), ("XO", v1, n1), ("XC", v2, n2), ("XM", v1, n1), ("XV", v1, n1)):
                if (df.kind == k).any():
                    cell[k] = stats(df.loc[df.kind == k, col], neg)
            cell["NEG_v1"], cell["NEG_v2"] = stats(pd.Series(n1), None), stats(pd.Series(n2), None)
            cell["missing"] = int(v1[col].isna().sum() + v2[col].isna().sum())
            table.setdefault(col, {})[L] = cell
    json.dump({"dataset": a.dataset, "table": table}, open(f"{a.out}/table_norm.json", "w"), indent=1)
    out = [f"# Normalized-IR edit distance, {a.dataset}", "",
           "Cells: mean ± std [AUC vs NEG of the same run]. XA, XC: v2 pairs (new definitions); XO, XM, XV: R2 pairs. "
           "Normalized token Levenshtein, 0 = identical.", ""]
    for col, title in FORMS:
        if col not in table:
            continue
        kinds = [k for k in ("XA", "XO", "XC", "XM", "XV") if any(k in c for c in table[col].values())]
        out += [f"## {title}", "", "| level | " + " | ".join(kinds) + " | NEG (R2) | NEG (v2) | missing |",
                "|---|" + "---|" * (len(kinds) + 3)]
        for L, c in table[col].items():
            cells = [f"{c[k]['mean']:.3f} ± {c[k]['std']:.3f} [{c[k]['auc']:.3f}]" if k in c else "–" for k in kinds]
            out.append(f"| {L} | " + " | ".join(cells) + f" | {c['NEG_v1']['mean']:.3f} ± {c['NEG_v1']['std']:.3f} | "
                       f"{c['NEG_v2']['mean']:.3f} ± {c['NEG_v2']['std']:.3f} | {c['missing']} |")
        out.append("")
    open(f"{a.out}/summary_norm.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
