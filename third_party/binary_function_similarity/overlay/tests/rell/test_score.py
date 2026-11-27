"""Small constructed qualification fixtures; never formal experiment rows."""
import json
from pathlib import Path

import pandas as pd
import pytest

from rell import score
from rell.evaluation import FeatureScorer
from rell.protocol import CATEGORIES, PAIR_COLUMNS


def dataset_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(score, 'VALIDATION_TASKS', {'XM': 1})
    monkeypatch.setattr(score, 'TEST_TASKS', {'XM': 1})
    monkeypatch.setattr(score, 'RANK_TASKS', {'XM': 1})
    root = tmp_path / 'dataset'
    root.mkdir()
    frames = {}
    for split, project, names in [
            ('training', 'openssl', ['train', 'train']),
            ('validation', 'zlib', ['validation', 'validation', 'vnegative']),
            ('testing', 'nmap', ['test', 'test'] + [f'negative{i}' for i in range(100)])]:
        rows = []
        for i, name in enumerate(names):
            rows.append(dict(zip(CATEGORIES, [project, 'lib', 'x', '64', 'gcc', 'gcc_5', 'O0']),
                             idb_path=f'IDBs/Dataset-1/{project}/x64-gcc-5-O0_lib.i64',
                             fva=hex(i+1), func_name=name, bb_num=5, hashopcodes=f'{split}-{i}'))
        frame = pd.DataFrame(rows)
        frame.to_csv(root / f'{split}_Dataset-1.csv')
        frames[split] = frame
    def write_pairs(split, rank, kind, ids):
        frame = frames[split]
        values = frame[['idb_path', 'fva', 'func_name']].values
        pairs = pd.DataFrame([list(values[0]) + list(values[i]) + ['XM'] for i in ids], columns=PAIR_COLUMNS)
        dest = root / 'pairs' / split
        dest.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(dest / f'{kind}_{"rank_" if rank else ""}{split}_Dataset-1.csv')
    for split in ['validation', 'testing']:
        write_pairs(split, False, 'pos', [1])
        write_pairs(split, False, 'neg', [2])
    write_pairs('testing', True, 'pos', [1])
    write_pairs('testing', True, 'neg', range(2, 102))
    return root, frames


def test_complete_audit_and_real_feature_scoring_pipeline(tmp_path, monkeypatch):
    root, frames = dataset_fixture(tmp_path, monkeypatch)
    audit = score.audit_dataset(root)
    assert audit['status'] == 'passed'
    assert audit['splits']['testing']['functions'] == 102
    test = frames['testing']
    features = pd.DataFrame({'path': test.idb_path, 'address': test.fva,
                            'catalog_hash_list': ['1;2', '1;2'] + ['3;4'] * 100})
    source = tmp_path / 'features.csv'
    features.to_csv(source, index=False)
    output = tmp_path / 'results'
    manifest = score.score_dataset(root, [source], 'catalog1', 'qualification fixture', output)
    assert manifest['feature_functions'] == 102
    metrics = pd.read_csv(output / 'metrics.csv')
    assert metrics.loc[metrics.metric_family == 'similarity', 'AUC'].item() == 1
    assert metrics.loc[metrics.metric_family == 'ranking', 'MRR@10'].item() == 1
    assert metrics.loc[metrics.metric_family == 'ranking', 'Recall@1'].item() == 1
    with pytest.raises(FileExistsError):
        score.score_dataset(root, [source], 'catalog1', 'qualification fixture', output)


def test_filter_discrepancy_report_does_not_permit_scoring(tmp_path, monkeypatch):
    root, frames = dataset_fixture(tmp_path, monkeypatch)
    train = frames['training']
    train.loc[1, 'hashopcodes'] = train.loc[0, 'hashopcodes']
    train.to_csv(root / 'training_Dataset-1.csv')
    report = score.audit_dataset(root, report_only=True)
    assert report['status'] == 'discrepancies'
    assert 'opcode hash duplication' in report['issues'][0]
    with pytest.raises(ValueError, match='opcode hash duplication'):
        score.audit_dataset(root)


def test_missing_candidate_rejected_and_partial_retained(tmp_path, monkeypatch):
    root, frames = dataset_fixture(tmp_path, monkeypatch)
    f = frames['testing'].iloc[:2]
    features = pd.DataFrame({'path': f.idb_path, 'address': f.fva, 'catalog_hash_list': ['1', '1']})
    source = tmp_path / 'missing.csv'
    features.to_csv(source, index=False)
    with pytest.raises(ValueError, match='Missing feature'):
        score.score_dataset(root, [source], 'catalog1', 'fixture', tmp_path / 'results')
    assert not (tmp_path / 'results').exists()
    assert (tmp_path / 'results.partial' / 'dataset_audit.json').exists()
    assert not (tmp_path / 'results.partial' / 'metrics.csv').exists()


def test_repeated_csv_headers_counted(tmp_path):
    source = tmp_path / 'fss.csv'
    source.write_text('path,address,hashes0,hashes1\nx,0x1,18446744073709551615,0\npath,address,hashes0,hashes1\n')
    features, headers, hashes = score.load_features([source], 'fss')
    assert headers == 1
    assert FeatureScorer(features, 'fss').data[('x', '0x1')] == (2**64 - 1, 0)
    assert len(hashes[str(source)]) == 64


def test_invalid_fss_word_rejected():
    data = pd.DataFrame([['x', '0x1', '-1', '0']], columns=['path', 'address', 'hashes0', 'hashes1'])
    with pytest.raises(ValueError, match='unsigned'): FeatureScorer(data, 'fss')
