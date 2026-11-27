"""Smoke test of the frozen scorer (Scripts/scoring/score_candidates.py) on a synthetic published list set (CPU only).

Case 1: every positive has the anchor's own embedding -> rank 1 for every query (R@1 = MRR = 100).
Case 2: every positive is the anchor's opposite vector -> every negative scores higher (rank = P, R@1 = 0).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORER = ROOT / 'Scripts' / 'scoring' / 'score_candidates.py'
N, DIM, Q = 10200, 16, 24


def make_lists(tmp: Path, emb: np.ndarray, positives: np.ndarray) -> Path:
    lists = tmp / 'lists' / 'synthetic'
    task = lists / 'XA'
    task.mkdir(parents=True)
    rng = np.random.default_rng(0)
    anchors = np.arange(Q, dtype=np.uint32)
    np.save(task / 'anchors.npy', anchors)
    np.save(task / 'positives.npy', positives.astype(np.uint32))
    for p in (100, 10000):
        neg = rng.integers(2 * Q, N, size=(Q, p - 1), dtype=np.uint32)  # never an anchor or a positive
        np.save(task / f'neg_p{p}_000.npy', neg)
    (lists / 'summary.json').write_text(json.dumps(
        {'tasks': {'XA': {'queries': Q, 'pools': {'100': {'neg_files': 1}, '10000': {'neg_files': 1}}}}}))
    (lists / 'MANIFEST.json').write_text(json.dumps({'complete': True, 'protocol': {'name': 'synthetic'}}))
    return lists


def run(tmp: Path, emb: np.ndarray, positives: np.ndarray, label: str) -> dict:
    lists = make_lists(tmp / label, emb, positives)
    np.save(tmp / label / 'emb.npy', emb)
    out = tmp / label / 'scores'
    subprocess.run([sys.executable, str(SCORER), str(lists), str(tmp / label / 'emb.npy'), str(out), label,
                    '--device', 'cpu'], check=True, capture_output=True, text=True)
    return json.loads((out / label / 'synthetic' / 'results.json').read_text())['tasks']['XA']


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_scorer_identical_positive_ranks_first(tmp_path):
    rng = np.random.default_rng(1)
    emb = unit(rng.standard_normal((N, DIM)))
    emb[Q:2 * Q] = emb[:Q]                                  # positive i = copy of anchor i
    res = run(tmp_path, emb, np.arange(Q, 2 * Q), 'identical')
    for p in ('pool100', 'pool10000'):
        assert res[p]['R1'] == 100.0 and res[p]['MRR'] == 100.0


def test_scorer_opposite_positive_ranks_last(tmp_path):
    rng = np.random.default_rng(2)
    emb = unit(rng.standard_normal((N, DIM)))
    emb[Q:2 * Q] = -emb[:Q]                                 # positive i = opposite of anchor i
    res = run(tmp_path, emb, np.arange(Q, 2 * Q), 'opposite')
    ranks = np.load(tmp_path / 'opposite' / 'scores' / 'opposite' / 'synthetic' / 'XA' / 'rank_p100.npy')
    assert res['pool100']['R1'] == 0.0 and (ranks == 100).all()
