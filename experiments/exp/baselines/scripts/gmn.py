"""S5: GMN (matching, pair-dependent) on the frozen cpu_seed42 Pool100 lists; one shard of the list blocks.

Model loading, batching (20 pairs), pair_similarity and the strict-greater rank rule are copied from
compiler_subset/gmn_shared.py; only the list plumbing is (tasks XA/XO/XC/XM, one subset per dataset, list files
verified against the MANIFEST). Runs inside rell-gmn:cpu with the code at /repo.
Rows: --functions maps pool `row` (full_pool_index) -> (idb_path, fva) of this input; --features is the opcode-matrix
dict (graph_func_dict_opc_200.json) built with this model's training vocabulary.
usage: gmn.py --model M --features F --functions C --lists D --output O --shard i --shards n
       gmn.py ... --aggregate     (after all shards: per-task ranks.npy + metrics)
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'
TASKS = ['XA', 'XO', 'XC', 'XM']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def blocks(lists):
    manifest = json.loads((lists / 'MANIFEST.json').read_text())
    summary = json.loads((lists / 'summary.json').read_text())
    out = []
    for task in TASKS:
        n = summary['tasks'][task]['pools']['100']['neg_files']
        begin = 0
        for i in range(n):
            name = f'{task}/neg_p100_{i:03d}.npy'
            count = manifest['files'][name]['shape'][0] if isinstance(manifest['files'], dict) else None
            out.append((task, name, begin, count))
            begin += count
    return manifest, summary, out


def verified(lists, manifest, name):
    path = lists / name
    entry = manifest['files'][name]
    if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
        raise ValueError('list file mismatch ' + name)
    return np.load(path, mmap_mode='r')


def aggregate(a):
    lists, out = Path(a.lists), Path(a.output)
    manifest, summary, bl = blocks(lists)
    sys.path.insert(0, '/repo')
    from compiler_subset.metrics import metrics
    for task in TASKS:
        parts = [b for b in bl if b[0] == task]
        ranks = np.concatenate([np.load(out / 'blocks' / task / (Path(name).stem + '.npy')) for _, name, _, _ in parts])
        assert len(ranks) == summary['tasks'][task]['queries']
        t = out / f'{task}_p100'
        t.mkdir(parents=True, exist_ok=True)
        np.save(t / 'ranks.npy', ranks)
        r = metrics(ranks, 100)
        r.update(task=task, method='gmn_matching', ranks_sha256=sha(t / 'ranks.npy'),
                 list_manifest_sha256=sha(lists / 'MANIFEST.json'))
        (t / 'complete.json').write_text(json.dumps(r, indent=2) + '\n')
        print(task, 'R@1', round(r['Recall_at_1'] * 100, 2), 'MRR', round(r['MRR_full'] * 100, 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    for k in ['--model', '--features', '--functions', '--lists', '--output']:
        p.add_argument(k, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--aggregate', action='store_true')
    p.add_argument('--probe', action='store_true')
    a = p.parse_args()
    if a.aggregate:
        return aggregate(a)
    root = Path('/repo')
    sys.path.insert(0, str(root / 'Models/GGSNN-GMN/NeuralNetwork'))
    import networkx as nx
    from core.gnn_model import GNNModel
    from core.build_dataset import fill_feed_dict
    from core.graph_factory_utils import str_to_scipy_sparse, pack_batch
    config = json.loads((Path(a.model) / 'config.json').read_text())
    assert config['model_type'] == 'matching' and config['batch_size'] == 20
    config['checkpoint_dir'] = a.model + '/checkpoints'
    fdict = json.loads(Path(a.features).read_text())
    funcs = pd.read_csv(a.functions)
    assert not funcs.full_pool_index.duplicated().any()
    lookup = {int(r.full_pool_index): (r.idb_path, r.fva) for r in funcs.itertuples()}

    @lru_cache(maxsize=20000)
    def decode(i):
        b, ea = lookup[int(i)]
        f = fdict[b][ea]
        return nx.DiGraph(str_to_scipy_sparse(f['graph'])), str_to_scipy_sparse(f['opc'])

    class Generator:
        def __init__(self, left, right):
            self.left, self.right = left, right

        def pairs(self):
            for k in range(0, len(self.left), 20):
                graphs, features = [], []
                for j in range(k, k + 20):
                    i = j % len(self.left)
                    g1, f1 = decode(self.left[i])
                    g2, f2 = decode(self.right[i])
                    graphs.append((g1, g2))
                    features.append((f1, f2))
                yield pack_batch(graphs, features, True, nofeatures_size=config['bb_features_size'])

    initial = np.array(list(lookup)[:20])
    m = GNNModel(config)
    m._model_initialize(Generator(initial, initial), is_training=False)
    m._create_tfsaver()
    m._restore_model()

    def scores(left, right):
        result = []
        for batch in Generator(left, right).pairs():
            result.extend(m._session.run(m._tensors['metrics']['evaluation']['pair_similarity'],
                                         feed_dict=fill_feed_dict(m._placeholders, batch)))
        result = np.asarray(result[:len(left)], dtype=np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite GMN output')
        return result

    lists, out = Path(a.lists), Path(a.output)
    if a.probe:
        # 2,000 fixed pairs: author GraphFactoryInference (build_testing_generator) vs this scorer's batching
        from core.build_dataset import build_testing_generator
        out.mkdir(parents=True, exist_ok=True)
        rows = np.array(sorted(lookup))
        rng = np.random.default_rng(198)
        left, right = rows[rng.integers(0, len(rows), 2000)], rows[rng.integers(0, len(rows), 2000)]
        frame = pd.DataFrame({'idb_path_1': [lookup[i][0] for i in left], 'fva_1': [lookup[i][1] for i in left],
                              'idb_path_2': [lookup[i][0] for i in right], 'fva_2': [lookup[i][1] for i in right]})
        frame.to_csv(out / 'probe_pairs.csv', index=False)
        config['testing']['features_testing_path'] = a.features
        ref = []
        for batch in build_testing_generator(config, str(out / 'probe_pairs.csv')).pairs():
            ref.extend(m._session.run(m._tensors['metrics']['evaluation']['pair_similarity'],
                                      feed_dict=fill_feed_dict(m._placeholders, batch)))
        ref = np.asarray(ref[:len(frame)], dtype=np.float32)
        mine = scores(left, right)
        delta = float(np.max(np.abs(ref - mine)))
        (out / 'probe.json').write_text(json.dumps({'pairs': len(frame), 'max_absolute_difference': delta,
                                                    'passed': delta == 0.0}, indent=1))
        print('PROBE max abs diff', delta, flush=True)
        m._session.close()
        return
    manifest, summary, bl = blocks(lists)
    pool = verified(lists, manifest, 'pool_rows.npy')
    assert all(int(i) in lookup for i in pool)
    identity = {'source_sha256': sha(__file__), 'features_sha256': sha(a.features), 'functions_sha256': sha(a.functions),
                'checkpoints': {x.name: sha(x) for x in (Path(a.model) / 'checkpoints').glob('*') if x.is_file()},
                'list_manifest_sha256': sha(lists / 'MANIFEST.json'), 'pool': 100}
    for k, (task, name, begin, count) in enumerate(bl):
        if k % a.shards != a.shard:
            continue
        target = out / 'blocks' / task
        target.mkdir(parents=True, exist_ok=True)
        rp, marker = target / (Path(name).stem + '.npy'), target / (Path(name).stem + '.json')
        if marker.exists():
            assert json.loads(marker.read_text())['identity'] == identity
            continue
        anchors = verified(lists, manifest, task + '/anchors.npy')
        positive = verified(lists, manifest, task + '/positives.npy')
        negative = verified(lists, manifest, name)
        assert negative.shape == (count, 99)
        ranks = np.empty(count, dtype=np.int32)
        start = time.monotonic()
        for b in range(0, count, 64):
            e = min(b + 64, count)
            aa, pp, nn = anchors[begin + b:begin + e], positive[begin + b:begin + e], negative[b:e]
            cand = np.column_stack([pp, nn])
            s = scores(np.repeat(aa, 100), cand.ravel()).reshape(-1, 100)
            ranks[b:e] = 1 + np.sum(s[:, 1:] > s[:, :1], axis=1)
            if b % 1024 == 0:
                print(json.dumps({'shard': a.shard, 'task': task, 'block': name, 'done': e, 'of': count,
                                  'seconds': round(time.monotonic() - start)}), flush=True)
        np.save(rp, ranks)
        marker.write_text(json.dumps({'identity': identity, 'task': task, 'begin': begin, 'queries': count,
                                      'seconds': time.monotonic() - start,
                                      'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}, indent=1))
        print('COMPLETED', name, flush=True)
    m._session.close()


if __name__ == '__main__':
    main()
