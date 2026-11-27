"""S5: score a baseline on the frozen cpu_seed42 lists (vector cosine, FSS Hamming, Catalog1 Jaccard).

Same rank semantics as compiler_subset/score_shared.py (strict-greater, positive-favoring ties, repeated negatives kept,
full MRR) and the same native kernels (compiler_subset.native: fss_ranks, Catalog.ranks; fp32 einsum for vectors).
Only the protocol plumbing is specific: lists from lists/cpu_seed42/<dataset> (PUBLISHED.json + MANIFEST
hashes), rows = pools/<dataset>/keys.parquet `row`, groups and task checks from the keys columns (plan §2).
Features: a directory with functions.csv (full_pool_index, idb_path, fva) + complete.json, and embeddings.npy (vector),
fss.npy (fss) or the Catalog arrays (catalog1) - the prepare_signatures.py / s2v_embeddings.py layouts.
Every pool row must have a feature (the pool was built so); otherwise it fails.
usage: score.py <dataset> <method vector|fss|catalog1> <features dir> <output dir> <pool 100|10000> [threads] [tasks...]
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path('/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell')
sys.path.insert(0, str(CODE))
from compiler_subset.metrics import metrics  # noqa: E402
from compiler_subset.native import Catalog, fss_ranks  # noqa: E402
from compiler_subset.score_shared import vector_ranks  # noqa: E402

EXP = Path('/artifact/rell/workspace/exp')
FAM = {'arm32': 'arm', 'arm64': 'arm', 'mips32': 'mips', 'mips64': 'mips', 'x86': 'x86', 'x64': 'x86'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()


def load_lists(dataset):
    root = EXP / 'lists/cpu_seed42'
    pub = json.loads((root / 'PUBLISHED.json').read_text())
    assert pub['protocol'] == 'cpu_seed42' and pub['subsets'][dataset]['tests'] == 'PASS'
    d = root / dataset
    assert sha(d / 'MANIFEST.json') == pub['subsets'][dataset]['manifest_sha256']
    keys_path = EXP / pub['subsets'][dataset]['keys']
    assert sha(keys_path) == pub['subsets'][dataset]['keys_sha256']
    return d, json.loads((d / 'MANIFEST.json').read_text()), json.loads((d / 'summary.json').read_text()), keys_path


def task_check(keys, task, a, p):
    fam = keys.arch.map(FAM).to_numpy()
    bits, comp, ver, opt = (keys[c].to_numpy() for c in ('bits', 'compiler', 'version', 'opt'))
    same_isa = (fam[a] == fam[p]) & (bits[a] == bits[p])
    ok = {'XA': (fam[a] != fam[p]) & (bits[a] == bits[p]) & (comp[a] == comp[p]) & (ver[a] == ver[p]) & (opt[a] == opt[p]),
          'XO': same_isa & (comp[a] == comp[p]) & (ver[a] == ver[p]) & (opt[a] != opt[p]),
          'XC': same_isa & (comp[a] != comp[p]) & (opt[a] == opt[p]),
          'XM': a != p}[task]
    if not ok.all():
        raise ValueError('positive violates ' + task)


def main():
    dataset, method, fdir, out, pool = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    tasks = sys.argv[7:] or ['XA', 'XO', 'XC', 'XM']
    d, manifest, summary, keys_path = load_lists(dataset)
    keys = pd.read_parquet(keys_path)
    assert (keys.row.to_numpy() == np.arange(len(keys))).all()
    # exactly the sampler's group key (s3/sample.py)
    gkey = (keys.project + '\0' + keys.library + '\0' + keys.function_name) if dataset == 'dataset1' \
        else (keys.program + '\0' + keys.function_name)
    groups = pd.factorize(gkey)[0]
    meta = json.loads((fdir / 'complete.json').read_text())
    funcs = pd.read_csv(fdir / 'functions.csv')
    if sha(fdir / 'functions.csv') != meta['function_list_sha256']:
        # s2v_embeddings.py records the sha of its INPUT table (csv module, CRLF) but re-writes functions.csv with
        # pandas (LF): same content, different line endings. Accept only that exact difference.
        crlf = (fdir / 'functions.csv').read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        assert hashlib.sha256(crlf).hexdigest() == meta['function_list_sha256'], 'function list changed'
    for name, digest in meta.get('outputs', {}).items():
        if sha(fdir / name) != digest:
            raise ValueError('feature hash mismatch ' + name)
    index = np.full(len(keys), -1, dtype=np.int64)
    index[funcs.full_pool_index.to_numpy()] = np.arange(len(funcs))
    poolrows = np.load(d / 'pool_rows.npy')
    missing = index[poolrows] < 0
    allow = os.environ.get('ALLOW_MISSING') == '1'  # 2026-11-10, O3 .re only: Catalog1 has no valid signature for a few tiny merged functions
    if missing.any() and not allow:
        raise ValueError(f'{int(missing.sum())} pool rows have no feature')
    nmiss = int(missing.sum()); missing_rows = set(poolrows[missing].tolist())
    miss = index < 0
    if nmiss:  # missing anchor/positive -> rank = pool (a miss); missing negative -> scored as the first scorable row's feature
        index = np.where(miss, int(index[index >= 0][0]), index)
    if method == 'vector':
        feats = np.load(fdir / 'embeddings.npy', mmap_mode='r')
        assert sha(fdir / 'embeddings.npy') == meta['embedding_sha256']
    elif method == 'fss':
        feats = np.load(fdir / 'fss.npy', mmap_mode='r')
    else:
        feats = Catalog.__new__(Catalog)
        for n in ['offsets', 'values', 'token_offsets', 'tokens', 'inv_offsets', 'inv_rows']:
            setattr(feats, n, np.load(fdir / (n + '.npy'), mmap_mode='r'))
    identity = {'list_manifest_sha256': sha(d / 'MANIFEST.json'), 'feature_complete_sha256': sha(fdir / 'complete.json'),
                'method': method, 'scorer_sha256': sha(__file__)}
    out.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        target = out / f'{task}_p{pool}'
        if (target / 'complete.json').exists():
            old = json.loads((target / 'complete.json').read_text())
            assert old['identity'] == identity, 'completed scoring provenance changed'
            continue
        target.mkdir(exist_ok=True)
        anchors = np.load(d / task / 'anchors.npy')
        pos = np.load(d / task / 'positives.npy')
        task_check(keys, task, anchors, pos)
        files = [d / task / f'neg_p{pool}_{i:03d}.npy' for i in range(summary['tasks'][task]['pools'][str(pool)]['neg_files'])]
        ranks = np.empty(len(anchors), dtype=np.int32)
        off, start = 0, time.monotonic()
        step = 32 if pool == 100 else 4
        for f in files:
            neg = np.load(f, mmap_mode='r')
            assert neg.shape[1] == pool - 1
            for b in range(0, len(neg), step):
                e = min(b + step, len(neg))
                aa, pp, nn = anchors[off + b:off + e], pos[off + b:off + e], np.asarray(neg[b:e])
                if (groups[aa] != groups[pp]).any() or (groups[nn] == groups[aa][:, None]).any():
                    raise ValueError('group violation in list')
                ai, pi, ni = index[aa], index[pp], index[nn]
                if method == 'vector':
                    r = vector_ranks(feats, ai, pi, ni)
                elif method == 'fss':
                    r = fss_ranks(feats, ai, pi, ni, threads)
                else:
                    r = feats.ranks(ai, pi, ni, threads)
                if nmiss:
                    r = np.where(miss[aa] | miss[pp], pool, r)
                ranks[off + b:off + e] = r
            off += len(neg)
            print(json.dumps({'task': task, 'pool': pool, 'done': off, 'total': len(anchors),
                              'seconds': round(time.monotonic() - start, 1)}), flush=True)
        assert off == len(anchors)
        np.save(target / 'ranks.npy', ranks)
        res = metrics(ranks, pool)
        if nmiss: res['missing_feature_rows'] = nmiss; res['missing_rule'] = 'anchor/positive missing -> rank=pool; negative missing -> first scorable row feature'
        res.update(identity=identity, dataset=dataset, task=task, seconds=time.monotonic() - start,
                   ranks_sha256=sha(target / 'ranks.npy'))
        (target / 'complete.json').write_text(json.dumps(res, indent=2) + '\n')
        print(task, pool, 'R@1', round(res['Recall_at_1'] * 100, 2), 'MRR', round(res['MRR_full'] * 100, 2), flush=True)


if __name__ == '__main__':
    main()
