"""Which irnorm step moves the Oc AUC? Re-run sample_check's pairs with single steps switched off.

  norm            irnorm.normalize as delivered
  keep_decls      same, but the declare / external-global lines are kept (renamed like the body)
  canon+drop      canon (locals renamed only) with the out-of-body lines dropped
"""
import random
import sys

import numpy as np
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, "/artifact/rell/workspace/data/stats/irsim/code")
from irsim_text import canon  # noqa: E402
import irnorm  # noqa: E402
from sample_check import N, auc, load  # noqa: E402


def keep_decls(x):
    return irnorm.normalize(x, keep_decls=True)


def canon_drop(x):
    return canon("\n".join(irnorm.body_lines(x)))


VARIANTS = {"norm": irnorm.normalize, "keep_decls": keep_decls, "canon+drop": canon_drop}


def main():
    rnd = random.Random(42)
    o0, oc = load("O0"), load("Oc")
    keys = sorted(set(o0) & set(oc))
    prog = lambda k: (k[0].split("_", 1)[1], k[1])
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
    print("| level | variant | POS | NEG | AUC |\n|---|---|---|---|---|")
    for level, texts in (("O0", o0), ("Oc", oc)):
        for name, f in VARIANTS.items():
            d = lambda a, b: Levenshtein.normalized_distance(f(texts[a]).split(), f(texts[b]).split())
            p = np.array([d(a, b) for a, b in pos])
            q = np.array([d(a, b) for a, b in neg])
            print(f"| {level} | {name} | {p.mean():.3f} ± {p.std():.3f} | {q.mean():.3f} ± {q.std():.3f} | "
                  f"{auc(p, q):.3f} |", flush=True)


if __name__ == "__main__":
    main()
