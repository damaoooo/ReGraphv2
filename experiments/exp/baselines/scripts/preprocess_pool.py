"""S5: opcode-matrix preprocessing of one test pool (dataset x input) with that input's TRAINING vocabulary.

Same author construction as baseline_O0/coreutils/preprocess_cu.py (create_functions_dict + pad_opcode_capacity to
200 + gmn_to_s2v), then the finalize rule of cu_features.py: a pool row is scorable for GMN/s2v iff its opcode matrix
decodes (nodes >= 1, rows == nodes, not an all-zero matrix). Writes functions_{gmn,s2v}.csv (full_pool_index, idb_path,
fva) and OOV statistics. Runs inside rell-gmn:cpu with the code at /repo.
usage: python preprocess_pool.py <pool dir with disasm/> <keys.csv: row,idb_path,fva,re_fva> <original|Oc> <opcodes_dict.json> <out dir>
"""
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, '/repo')
from rell.prepare_neural import load  # noqa: E402
from rell.model_features import pad_opcode_capacity, gmn_to_s2v  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 23), b''):
            h.update(b)
    return h.hexdigest()


def main():
    pool, keys_path, variant, vocab_path, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    vocab = json.loads(vocab_path.read_text())
    module = load(Path('/repo/Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py'))
    tot = oov = 0
    unseen = Counter()
    for f in sorted((pool / 'disasm').glob('*.json')):
        jj = json.loads(f.read_text())
        idb = list(jj)[0]
        for ea, fn in jj[idb].items():
            if ea == 'arch':
                continue
            for bb in fn['basic_blocks'].values():
                for mn in bb['bb_mnems']:
                    tot += 1
                    if mn not in vocab:
                        oov += 1
                        unseen[mn] += 1
    data = module.create_functions_dict(str(pool / 'disasm'), vocab)
    pad_opcode_capacity(data, len(vocab), 200)
    import pandas as pd
    keys = pd.read_csv(keys_path, dtype=str, keep_default_na=False)
    keys['row'] = keys.row.astype(int)
    col = 'fva' if variant == 'original' else 're_fva'
    ok, bad = [], Counter()
    for r, idb, ea in zip(keys.row, keys.idb_path, keys[col]):
        g = data.get(idb, {}).get(ea.lower())
        if g is None:
            bad['missing'] += 1
            continue
        parts = g['opc'].split('::')
        nodes, nrows, cols = int(g['graph'].split('::')[-1]), int(parts[-2]), int(parts[-1])
        assert cols == 200
        if nodes < 1 or nrows != nodes or (not parts[0] and nodes != 200):
            bad['bad_matrix'] += 1
            continue
        ok.append((int(r), idb, ea.lower()))
    for name, body in [('graph_func_dict_opc_200.json', data), ('digraph_opcode_features_200.json', gmn_to_s2v(data))]:
        tmp = out / (name + '.partial')
        with tmp.open('w') as fh:
            json.dump(body, fh)
        tmp.replace(out / name)
    for m in ('gmn', 's2v'):
        with (out / f'functions_{m}.csv').open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['full_pool_index', 'idb_path', 'fva'])
            w.writerows(ok)
    report = {'pool_rows': len(keys), 'scorable': len(ok), 'unscorable': dict(bad), 'vocabulary_sha256': sha(vocab_path),
              'vocabulary_size': len(vocab), 'token_oov_rate': oov / max(1, tot), 'top_unseen': unseen.most_common(20),
              'seconds': time.monotonic() - start,
              'outputs': {n: sha(out / n) for n in ['graph_func_dict_opc_200.json', 'digraph_opcode_features_200.json',
                                                     'functions_gmn.csv', 'functions_s2v.csv']}}
    (out / 'preprocessing_complete.json').write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'outputs'}), flush=True)


if __name__ == '__main__':
    main()
