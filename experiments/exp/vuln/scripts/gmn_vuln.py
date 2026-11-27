"""S12: GMN (matching) similarities for the Dataset-Vulnerability searches of one arm. Runs inside rell-gmn:cpu, code at /repo.

Model loading, batching (20 pairs) and pair_similarity are those of baselines/scripts/gmn.py (copied from
compiler_subset/gmn_shared.py); only the pair plumbing differs: every query row against every candidate row of its
target that this arm has. Output: <out>/sims.npz with, per search key "<target>|<qarch>|<func>", the candidate rows and
their scores (float32), consumed by rank_vuln.py.
usage: gmn_vuln.py --model M --features graph_func_dict_opc_200.json --functions functions_gmn.csv --rows rows.csv
                   --searches searches.csv --output O [--probe]
"""
import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'


def main():
    p = argparse.ArgumentParser()
    for k in ['--model', '--features', '--functions', '--rows', '--searches', '--output']:
        p.add_argument(k, required=True)
    a = p.parse_args()
    sys.path.insert(0, '/repo/Models/GGSNN-GMN/NeuralNetwork')
    import networkx as nx
    from core.gnn_model import GNNModel
    from core.build_dataset import fill_feed_dict
    from core.graph_factory_utils import str_to_scipy_sparse, pack_batch
    config = json.loads((Path(a.model) / 'config.json').read_text())
    assert config['model_type'] == 'matching' and config['batch_size'] == 20
    config['checkpoint_dir'] = a.model + '/checkpoints'
    fdict = json.loads(Path(a.features).read_text())
    funcs = pd.read_csv(a.functions)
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

    rows = pd.read_csv(a.rows, keep_default_na=False)
    searches = pd.read_csv(a.searches)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    start = time.monotonic()
    for s in searches.itertuples():
        q = rows[(rows.role == 'query') & (rows.qarch == s.qarch) & (rows.func_name == s.func_name)].row.tolist()
        if len(q) != 1 or q[0] not in lookup:
            continue
        cand = np.array([r for r in rows[(rows.role == 'candidate') & (rows.target == s.target)].row if r in lookup])
        sc = scores(np.repeat(q[0], len(cand)), cand)
        key = f'{s.target}|{s.qarch}|{s.func_name}'
        res[key + '|rows'], res[key + '|scores'] = cand, sc
        print(json.dumps({'search': key, 'candidates': len(cand), 'seconds': round(time.monotonic() - start)}), flush=True)
    np.savez(out / 'sims.npz', **res)
    m._session.close()


if __name__ == '__main__':
    main()
