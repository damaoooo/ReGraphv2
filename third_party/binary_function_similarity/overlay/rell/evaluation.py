"""Validated author Dataset-1 score conversion and metrics (Cisco Talos MIT).

Ranking is the notebook's pessimistic tie rule and pool101, never full MRR.
Reject incomplete results rather than silently changing the evaluated coverage.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

KEYS = ['idb_path_1', 'fva_1', 'idb_path_2', 'fva_2']
ANCHOR = ['idb_path_1', 'fva_1']
THRESHOLDS = [1] + list(range(5, 55, 5))


def attach_scores(pairs, scores, *, alignment="pair"):
    if scores[KEYS].isna().any().any() or scores.sim.isna().any():
        raise ValueError('Missing score or identity')
    if alignment == "row":
        # Author neural exporters copy the complete input table and append sim.
        # Each occurrence belongs to its own task/batch; never collapse them.
        columns = [c for c in pairs.columns if c != 'sim']
        if (len(scores) != len(pairs) or set(columns) - set(scores.columns)
                or not pairs[columns].reset_index(drop=True).equals(
                    scores[columns].reset_index(drop=True))):
            raise ValueError('Score rows do not exactly match author input occurrences')
        out = pairs.copy()
        out['sim'] = scores.sim.to_numpy(copy=True)
        validate_pairs(out)
        return out
    if alignment != "pair":
        raise ValueError('Unknown score alignment')
    if scores.duplicated(KEYS).any():
        # A pair can occur in several tasks; collapsing identical scores is safe,
        # but conflicting repeated scores are not silently accepted.
        if (scores.groupby(KEYS).sim.nunique() > 1).any():
            raise ValueError('Conflicting scores for the same pair')
        scores = scores.drop_duplicates(KEYS)
    out = pairs.merge(scores[KEYS + ['sim']], on=KEYS, how='left', validate='many_to_one', sort=False)
    validate_pairs(out)
    return out


def validate_pairs(frame):
    required = KEYS + ['db_type', 'sim']
    if set(required) - set(frame):
        raise ValueError('Missing pair fields')
    if frame[required].isna().any().any() or not np.isfinite(frame.sim).all():
        raise ValueError('Missing or nonfinite pair scores')
    if ((frame.idb_path_1 == frame.idb_path_2) & (frame.fva_1 == frame.fva_2)).any():
        raise ValueError('Self pair in evaluation')


def ranking_metrics(positive, negative):
    validate_pairs(positive)
    validate_pairs(negative)
    if set(positive.db_type) != set(negative.db_type) or not len(positive):
        raise ValueError('Both positive and negative examples required for each task')
    result = []
    for task in sorted(set(positive.db_type)):
        pos, neg = positive[positive.db_type == task], negative[negative.db_type == task]
        # Upstream generates unique pairs, not unique anchors, but evaluator
        # asserts exactly 100 negatives per anchor. Fail this incompatibility
        # openly rather than choosing a first positive or resampling anchors.
        if pos.duplicated(ANCHOR).any():
            raise ValueError('Repeated ranking anchor: author evaluator requires exactly 100 negatives per anchor')
        if neg.duplicated(KEYS).any():
            raise ValueError('Duplicate negative candidate')
        if len(pos.merge(neg, on=KEYS)):
            raise ValueError('Positive/negative pair conflict')
        pmap = dict(zip(pos[ANCHOR].itertuples(index=False, name=None), pos.sim))
        grouped = neg.groupby(ANCHOR, sort=True)
        if set(grouped.groups) != set(pmap):
            raise ValueError('Positive/negative anchor mismatch')
        ranks = []
        for key, group in grouped:
            if len(group) != 100:
                raise ValueError(f'Incomplete author pool: {key} has {len(group)} negatives, expected 100')
            ranks.append(float(102 - rankdata([pmap[key]] + list(group.sim), method='min')[0]))
        rr = sum(1 / r if r <= 10 else 0 for r in ranks) / len(ranks)
        row = {'task': task, 'queries': len(pos), 'pool_size': 101, 'MRR@10': rr}
        row.update({f'Recall@{k}': sum(r <= k for r in ranks) / len(pos) for k in THRESHOLDS})
        result.append(row)
    return pd.DataFrame(result)


def auc_metrics(positive, negative):
    validate_pairs(positive)
    validate_pairs(negative)
    if set(positive.db_type) != set(negative.db_type) or not len(positive):
        raise ValueError('Both positive and negative examples required for each task')
    rows = []
    for task in sorted(set(positive.db_type)):
        pos, neg = positive[positive.db_type == task], negative[negative.db_type == task]
        score = roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos.sim) + list(neg.sim))
        rows.append({'task': task, 'positive_pairs': len(pos), 'negative_pairs': len(neg), 'AUC': score})
    return pd.DataFrame(rows)


def catalog_similarity(a, b):
    # Preserve author's set Jaccard, not positionwise minhash agreement.
    aa, bb = set(a.split(';')), set(b.split(';'))
    return len(aa & bb) / len(aa | bb)


def fss_similarity(a, b):
    return 1 - ((int(a[0]) ^ int(b[0])).bit_count() + (int(a[1]) ^ int(b[1])).bit_count()) / 128.0


class FeatureScorer:
    """Parse each function feature once across all four evaluation pair files."""
    def __init__(self, features, method):
        self.method = method
        if method == 'catalog1':
            keys, fields = ['path', 'address'], ['catalog_hash_list']
            encode = lambda r: frozenset(r[0].split(';'))
            self.compare = self._catalog
        elif method == 'fss':
            keys, fields = ['path', 'address'], ['hashes0', 'hashes1']
            encode = lambda r: (int(r[0]), int(r[1]))
            self.compare = fss_similarity
        elif method == 'asm2vec':
            keys, fields = ['idb_path', 'fva'], ['embeddings']
            encode = lambda r: np.array([float(x) for x in r[0].split(';')])
            self.compare = lambda a, b: 1 - cosine(a, b)
        else:
            raise ValueError('Unknown conversion method')
        if features.duplicated(keys).any() or features[keys + fields].isna().any().any():
            raise ValueError('Duplicate or missing feature identity/value')
        self.data = {tuple(r[:2]): encode(r[2:])
                     for r in features[keys + fields].itertuples(index=False, name=None)}
        if method == 'fss' and any(v < 0 or v >= 2**64 for value in self.data.values() for v in value):
            raise ValueError('FSS words must be unsigned 64-bit values')

    @staticmethod
    def _catalog(a, b):
        intersection = len(a & b)
        return intersection / (len(a) + len(b) - intersection)

    def score(self, pairs):
        output = pairs[KEYS].copy()
        sims = []
        for p1, a1, p2, a2 in output.itertuples(index=False, name=None):
            if (p1, a1) not in self.data or (p2, a2) not in self.data:
                raise ValueError(f'Missing feature for pair: {(p1, a1, p2, a2)}')
            sims.append(self.compare(self.data[p1, a1], self.data[p2, a2]))
        output['sim'] = sims
        if not np.isfinite(output.sim).all():
            raise ValueError('Nonfinite similarity')
        return output


def score_features(pairs, features, method):
    return FeatureScorer(features, method).score(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--positive-pairs', required=True)
    parser.add_argument('--negative-pairs', required=True)
    parser.add_argument('--positive-scores', required=True)
    parser.add_argument('--negative-scores', required=True)
    parser.add_argument('--metric', choices=['rank', 'auc'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    pos = attach_scores(pd.read_csv(args.positive_pairs), pd.read_csv(args.positive_scores))
    neg = attach_scores(pd.read_csv(args.negative_pairs), pd.read_csv(args.negative_scores))
    result = (ranking_metrics if args.metric == 'rank' else auc_metrics)(pos, neg)
    result.to_csv(args.output, index=False)
    print(result.to_json(orient='records', indent=2))


if __name__ == '__main__':
    main()
