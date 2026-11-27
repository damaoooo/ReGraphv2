import json
from rell.results import collect


def test_old_or_unprovenanced_scores_never_collected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'reports').mkdir()
    for root in ['runs/original', 'runs/fresh/original']:
        d = tmp_path / root / 'gmn_metrics'
        d.mkdir(parents=True)
        (d / 'formal_gate.json').write_text(json.dumps({'formal_ready': True}))
        (d / 'metrics.csv').write_text('task,MRR@10,Recall@1,AUC\nXM,0.9,0.8,0.7\n')
    assert all(r['MRR_at_10'] is None and r['status'] != 'complete' for r in collect())


def test_fresh_policy_gate_collects_exact_metrics(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'reports').mkdir()
    d = tmp_path / 'runs/fresh/Oc/catalog1_metrics'
    d.mkdir(parents=True)
    (d / 'formal_gate.json').write_text(json.dumps({
        'formal_ready': True, 'provenance_policy': 'fresh-binaries-ida9.4-v1.2'}))
    (d / 'metrics.csv').write_text('task,MRR@10,Recall@1,AUC\nXM,0.5,0.4,0.6\n')
    row = next(r for r in collect() if r['method'] == 'Catalog1' and r['input'] == 'Oc')
    assert row['status'] == 'complete'
    assert (row['MRR_at_10'], row['Recall_at_1'], row['AUC']) == (0.5, 0.4, 0.6)
