from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rell.evaluation import (attach_scores, auc_metrics, catalog_similarity, fss_similarity,
                             ranking_metrics, score_features)

ROOT = Path(__file__).resolve().parents[2]


def ranking_fixture():
    positives, negatives = [], []
    for i, positive_score in enumerate([2.0, .5, -1.0]):
        base = {'idb_path_1': 'a', 'fva_1': hex(i), 'db_type': 'XM'}
        positives.append(dict(base, idb_path_2='p', fva_2=hex(i), sim=positive_score))
        for j in range(100):
            negatives.append(dict(base, idb_path_2='n', fva_2=hex(j), sim=.5 if j < 9 else 0.0))
    return pd.DataFrame(positives), pd.DataFrame(negatives)


def test_exact_upstream_ranking_reference_and_hand_calculation():
    cells = json.loads((ROOT / 'Results/notebooks/MRR@10 and Recall@K.ipynb').read_text())['cells']
    env = {'stats': stats, 'defaultdict': defaultdict}
    exec(''.join(cells[4]['source']), env)
    pos, neg = ranking_fixture()
    expected = {}
    env['compute_ranking'](pos, neg, 'fixture', expected, 'min')
    actual = ranking_metrics(pos, neg).iloc[0]
    for metric, values in expected['XM'].items():
        if metric != 'model_name': assert actual[metric] == values[0]
    # Ranks 1,10,101: ties are pessimistic, MRR is truncated at10.
    assert actual['MRR@10'] == pytest.approx((1 + .1) / 3)
    assert actual['Recall@1'] == pytest.approx(1 / 3)
    assert actual['Recall@10'] == pytest.approx(2 / 3)
    assert actual.pool_size == 101


@pytest.mark.parametrize('mutation', ['missing', 'nan', 'infinite', 'self', 'repeat_anchor', 'repeat_negative', 'no_positive', 'no_negative'])
def test_bad_ranking_pool_rejected(mutation):
    pos, neg = ranking_fixture()
    if mutation == 'missing': neg = neg.iloc[1:]
    elif mutation == 'nan': neg.loc[0, 'sim'] = np.nan
    elif mutation == 'infinite': neg.loc[0, 'sim'] = np.inf
    elif mutation == 'self': pos.loc[0, ['idb_path_2', 'fva_2']] = ['a', '0x0']
    elif mutation == 'repeat_anchor': pos = pd.concat([pos, pos.iloc[:1]], ignore_index=True)
    elif mutation == 'repeat_negative': neg = pd.concat([neg, neg.iloc[:1]], ignore_index=True)
    elif mutation == 'no_positive': pos = pos.iloc[:0]
    else: neg = neg.iloc[:0]
    with pytest.raises(ValueError): ranking_metrics(pos, neg)


def test_score_merge_rejects_missing_and_conflicting_values():
    pos, _ = ranking_fixture()
    scores = pos.drop(columns='db_type')
    pairs = pos.drop(columns='sim')
    pd.testing.assert_frame_equal(attach_scores(pairs, scores), pos)
    with pytest.raises(ValueError): attach_scores(pairs, scores.iloc[1:])
    extra = scores.iloc[:1].copy()
    extra.sim = -10
    with pytest.raises(ValueError): attach_scores(pairs, pd.concat([scores, extra]))


def test_same_scores_for_pairs_repeated_across_tasks_do_not_duplicate_rows():
    pos, _ = ranking_fixture()
    score = pos.drop(columns='db_type')
    actual = attach_scores(pos.drop(columns='sim'), pd.concat([score, score]))
    assert len(actual) == len(pos)


def test_jaccard_not_positional_agreement_and_fss_128_bits():
    assert catalog_similarity('1;2;3', '3;2;4') == .5
    assert catalog_similarity('1;1', '1') == 1
    assert fss_similarity((0, 0), (2**64 - 1, 2**64 - 1)) == 0
    assert fss_similarity((1, 0), (0, 0)) == 127 / 128


def test_feature_converters_match_notebook_code():
    pairs = pd.DataFrame([{'idb_path_1': 'x', 'fva_1': '0x1', 'idb_path_2': 'x', 'fva_2': '0x2'}])
    for notebook, method, features in [
        ('Convert Catalog1 results.ipynb', 'catalog1', pd.DataFrame([
            ['x', '0x1', '1;2;3', 0], ['x', '0x2', '3;2;4', 0]], columns=['path', 'address', 'catalog_hash_list', 'time'])),
        ('Convert FunctionSimSearch results.ipynb', 'fss', pd.DataFrame([
            ['x', '0x1', 0, 0, 0], ['x', '0x2', 1, 2, 0]], columns=['path', 'address', 'hashes0', 'hashes1', 'time'])),
        ('Convert Asm2vec results.ipynb', 'asm2vec', pd.DataFrame([
            ['x', '0x1', '1;0'], ['x', '0x2', '1;1']], columns=['idb_path', 'fva', 'embeddings'])),
    ]:
        from scipy.spatial.distance import cosine
        env = {'np': np, 'pd': pd, 'tqdm': lambda x: x, 'cosine': cosine}
        cells = json.loads((ROOT / 'Results/notebooks' / notebook).read_text())['cells']
        for cell in cells:
            source = ''.join(cell['source'])
            if cell['cell_type'] == 'code' and source.startswith('def '): exec(source, env)
        fun = env['compute_embedding_similarity' if method == 'asm2vec' else 'compute_fuzzy_similarity']
        pd.testing.assert_frame_equal(score_features(pairs, features, method), fun(pairs.copy(), features.copy()))
        with pytest.raises(ValueError): score_features(pairs, features.iloc[:1], method)


def test_auc_hand_computable_ties():
    pos, neg = ranking_fixture()
    pos.sim = .5
    neg.sim = .5
    assert auc_metrics(pos, neg).iloc[0].AUC == .5
    pos.sim = 1
    assert auc_metrics(pos, neg).iloc[0].AUC == 1


def test_row_aligned_author_scores_preserve_distinct_occurrences():
    pos, _ = ranking_fixture()
    pairs = pd.concat([pos.iloc[:1], pos.iloc[:1]], ignore_index=True).drop(columns='sim')
    pairs['db_type'] = ['XA', 'XM']
    scores = pairs.copy()
    scores['sim'] = [0.5, 0.50000016]
    actual = attach_scores(pairs, scores, alignment='row')
    assert actual.sim.tolist() == [0.5, 0.50000016]
    assert actual.db_type.tolist() == ['XA', 'XM']
    with pytest.raises(ValueError, match='exactly match'):
        attach_scores(pairs, scores.iloc[::-1], alignment='row')
    scores.loc[1, 'fva_2'] = '0xdead'
    with pytest.raises(ValueError, match='exactly match'):
        attach_scores(pairs, scores, alignment='row')
