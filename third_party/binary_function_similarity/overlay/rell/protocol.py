"""Dataset-1 author protocol, adapted from Cisco Talos (MIT, 2019–2022).

The authoritative executable reference is DBs/Dataset-1/Dataset-1 creation.ipynb
at f0da093ed5662de51182822991ebee68c1a93cc2. See docs/AUTHOR_PROTOCOL.md.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import pandas as pd

CATEGORIES = ['project', 'library', 'arch', 'bit', 'compiler', 'version', 'optimizations']
TASKS_DICT = {
    'arch': [True, True, False, True, True, True, True],
    'bit': [True, True, True, False, True, True, True],
    'comp': [True, True, True, True, False, False, True],
    'ver': [True, True, True, True, True, False, True],
    'opt': [True, True, True, True, True, True, False],
    'XA': [True, True, False, False, True, True, True],
    'XA+XO': [True, True, False, False, True, True, False],
    'XC': [True, True, True, True, False, False, False],
    'XC+XB': [True, True, True, False, False, False, False],
}
TASKS_DICT['XO'] = TASKS_DICT['opt']
PROJECTS = {'training': ['openssl', 'clamav', 'curl', 'unrar'],
            'validation': ['zlib'], 'testing': ['z3', 'nmap']}
VALIDATION_TASKS = dict.fromkeys(['XA', 'XC', 'XC+XB', 'XM'], 10000)
TEST_TASKS = dict.fromkeys(['XA', 'XC', 'XC+XB', 'XM', 'arch', 'bit', 'comp', 'opt', 'ver'], 50000)
RANK_TASKS = dict.fromkeys(['XA', 'XC', 'XC+XB', 'XM'], 200)
PAIR_COLUMNS = ['idb_path_1', 'fva_1', 'func_name_1', 'idb_path_2', 'fva_2', 'func_name_2', 'db_type']


def compilation_variables(path):
    """Literal upstream parser: use canonical logical IDBs/Dataset-1 paths."""
    parts = path.split('/')[2:]
    if len(parts) != 2 or not path.startswith('IDBs/Dataset-1/'):
        raise ValueError('Expected logical IDBs/Dataset-1/<project>/<build>_<library>.i64 path: ' + path)
    project = parts[0]
    parts = parts[1].split('_')
    if len(parts) != 2 or not parts[1].endswith('.i64'):
        raise ValueError('Ambiguous upstream filename parser: ' + path)
    library = parts[1].replace('.i64', '')
    arch, comp, ver, opt = parts[0].split('-')
    bit = '32' if '32' in arch.replace('86', '32') else '64'
    arch = arch.replace('32', '').replace('64', '').replace('86', '')
    if comp == 'gcc':
        ver = 'gcc_' + ver
    return [project, library, arch, bit, comp, ver, opt]


def filter_functions(flowchart):
    """Preserve row order: global first-hash retention occurs before splits."""
    required = ['idb_path', 'fva', 'func_name', 'bb_num', 'bb_list', 'hashopcodes']
    if set(required) - set(flowchart):
        raise ValueError('Missing flowchart fields: ' + str(set(required) - set(flowchart)))
    if flowchart[required].isna().any().any():
        raise ValueError('Null identity/feature fields in flowchart')
    if flowchart.duplicated(['idb_path', 'fva']).any():
        raise ValueError('Duplicate function primary key')
    if not flowchart.fva.map(lambda x: isinstance(x, str) and x.startswith('0x')).all():
        raise ValueError('fva must be a hexadecimal string')
    stats = {'input_functions': len(flowchart)}
    df = flowchart.drop(columns='bb_list').copy()
    df = df[df.bb_num >= 5].copy()
    stats['after_minimum_5_blocks'] = len(df)
    df = df.drop_duplicates('hashopcodes', keep='first').copy()
    stats['after_global_hash_deduplication'] = len(df)
    supplied = set(CATEGORIES) & set(df.columns)
    if supplied and supplied != set(CATEGORIES):
        raise ValueError('Supply all source-build columns or none')
    if not supplied:
        metadata = [compilation_variables(p) for p in df.idb_path]
        for i, column in enumerate(CATEGORIES):
            df[column] = [row[i] for row in metadata]
    if df[CATEGORIES].isna().any().any():
        raise ValueError('Missing source compilation metadata')
    unknown = set(df.project) - set(sum(PROJECTS.values(), []))
    if unknown:
        raise ValueError('Unknown projects: ' + str(sorted(unknown)))
    splits = {s: df[df.project.isin(p)].reset_index(drop=True) for s, p in PROJECTS.items()}
    stats['before_name_filter'] = {s: len(d) for s, d in splits.items()}
    train, valid, test = (splits[s] for s in PROJECTS)
    r1 = set(train.func_name) & set(test.func_name)
    r2 = set(train.func_name) & set(valid.func_name)
    r3 = set(valid.func_name) & set(test.func_name)
    splits['training'] = train[~train.func_name.isin(r1 | r2)].reset_index(drop=True)
    splits['testing'] = test[~test.func_name.isin(r3)].reset_index(drop=True)
    stats['overlap_names'] = {'train_test': len(r1), 'train_validation': len(r2), 'validation_test': len(r3)}
    stats['before_singleton_filter'] = {s: len(d) for s, d in splits.items()}
    for split, frame in splits.items():
        sizes = frame.groupby(['library', 'func_name']).func_name.transform('size')
        splits[split] = frame[sizes >= 2].reset_index(drop=True)
    stats['after_singleton_filter'] = {s: len(d) for s, d in splits.items()}
    return splits, stats


class PairSampler:
    """Indexed equivalent of notebook cells 19/20; RNG draw order is preserved.

    No parallel sampling: notebook RNG state is shared across all tasks. Cache
    only candidate eligibility, never alter selection or rejection ordering.
    """
    def __init__(self, frame, rng, max_attempts=100_000_000):
        if list(frame.index) != list(range(len(frame))):
            raise ValueError('Sampling requires dense ordered zero-based index')
        self.frame, self.rng, self.max_attempts = frame, rng, max_attempts
        self.groups = {k: list(v) for k, v in frame.groupby(['library', 'func_name']).groups.items()}
        self.group_keys = list(self.groups)
        self.metadata = frame[CATEGORIES].to_numpy()
        self.names = frame.func_name.to_numpy()
        self.name_counts = Counter(self.names)
        self.cache = {}
        self.attempts = 0

    def tick(self):
        self.attempts += 1
        if self.attempts > self.max_attempts:
            raise RuntimeError('Sampling attempt budget exceeded; no smaller formal dataset is published')

    def positives(self, entry, left, task):
        key = (entry, left, task)
        if key not in self.cache:
            ids = self.groups[entry]
            if task == 'XM':
                result = [i for i in ids if i != left]
            else:
                mask = np.asarray(TASKS_DICT[task], dtype=bool)
                equal = self.metadata[ids] == self.metadata[left]
                eligible = np.all(equal == mask, axis=1)
                result = [i for i, yes in zip(ids, eligible) if yes and i != left]
            self.cache[key] = result
        return self.cache[key]

    def generate(self, num_pairs, task, *, exhaustive=False, num_negatives=1):
        if task != 'XM' and task not in TASKS_DICT:
            raise ValueError('Unknown author task: ' + task)
        if not self.groups or num_pairs <= 0 or num_negatives <= 0:
            raise ValueError('Nonempty eligible input and positive counts required')
        if exhaustive and num_negatives != 1:
            raise ValueError('Author exhaustive validation supports exactly one negative')
        pp, npairs, seen_p, seen_n = [], [], set(), set()
        negative_degree = Counter()
        if exhaustive:
            for entry, ids in self.groups.items():
                name = entry[1]
                negatives = np.flatnonzero(self.names != name)
                for left in ids:
                    for right in self.positives(entry, left, task):
                        pair = tuple(sorted((left, right)))
                        if pair in seen_p:
                            continue
                        seen_p.add(pair)
                        pp.append((left, right))
                        if negative_degree[left] >= len(negatives):
                            raise ValueError('Exhausted unique different-name negative pairs for anchor')
                        while True:
                            self.tick()
                            neg = int(self.rng.choice(negatives))
                            npair = tuple(sorted((left, neg)))
                            if npair not in seen_n:
                                seen_n.add(npair)
                                negative_degree[left] += 1
                                negative_degree[neg] += 1
                                npairs.append((left, neg))
                                break
            if len(pp) > num_pairs:
                selected = self.rng.sample(list(range(len(pp))), num_pairs)
                pp, npairs = [pp[i] for i in selected], [npairs[i] for i in selected]
            return pp, npairs
        # Detect impossible requests without materializing Cartesian pairs.
        directed_capacity = 0
        for entry, ids in self.groups.items():
            for left in ids:
                directed_capacity += len(self.positives(entry, left, task))
                self.cache.clear()
                if directed_capacity >= 2 * num_pairs:
                    break
            if directed_capacity >= 2 * num_pairs:
                break
        capacity = directed_capacity // 2
        if capacity < num_pairs:
            raise ValueError(f'{task} has only {capacity} unique eligible positive pairs; requested {num_pairs}')
        # Release preflight cache: formal all-function tables can be large.
        self.cache.clear()
        while len(pp) < num_pairs:
            self.tick()
            entry = self.rng.choice(self.group_keys)
            left = self.rng.choice(self.groups[entry])
            eligible = self.positives(entry, left, task)
            if not eligible:
                continue
            right = self.rng.choice(eligible)
            pair = tuple(sorted((left, right)))
            if pair in seen_p:
                continue
            seen_p.add(pair)
            pp.append((left, right))
            if len(self.frame) - self.name_counts[entry[1]] < num_negatives:
                raise ValueError('Insufficient different-name negative functions')
            for _ in range(num_negatives):
                if negative_degree[left] >= len(self.frame) - self.name_counts[entry[1]]:
                    raise ValueError('Exhausted unique different-name negative pairs for anchor')
                while True:
                    self.tick()
                    neg = self.rng.randint(0, len(self.frame) - 1)
                    if self.names[neg] == entry[1]:
                        continue
                    pair = tuple(sorted((left, neg)))
                    if pair not in seen_n:
                        seen_n.add(pair)
                        negative_degree[left] += 1
                        negative_degree[neg] += 1
                        npairs.append((left, neg))
                        break
        return pp, npairs


def pairs_to_frames(frame, dataset):
    values = frame[['idb_path', 'fva', 'func_name']].to_numpy()
    output = []
    for kind in ('pos', 'neg'):
        rows = [list(values[a]) + list(values[b]) + [task]
                for task, data in dataset.items() for a, b in data[kind]]
        output.append(pd.DataFrame(rows, columns=PAIR_COLUMNS))
    return tuple(output)


def generate_tasks(frame, task_counts, rng, *, exhaustive=False, num_negatives=1):
    sampler = PairSampler(frame, rng)
    data, selected = {}, set()
    for task, count in task_counts.items():
        print(f'Sampling {task}: {count} positive pairs', flush=True)
        pos, neg = sampler.generate(count, task, exhaustive=exhaustive, num_negatives=num_negatives)
        if not exhaustive and len(pos) != count:
            raise ValueError(f'{task}: only {len(pos)} of {count} positives; refusing incomplete formal output')
        data[task] = {'pos': pos, 'neg': neg}
        selected.update(i for pair in pos + neg for i in pair)
        sampler.cache.clear()
    return pairs_to_frames(frame, data), selected


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def filter_fingerprint():
    implementation = inspect.getsource(filter_functions) + inspect.getsource(compilation_variables)
    config = json.dumps({'projects': PROJECTS, 'columns': CATEGORIES, 'pandas': pd.__version__, 'numpy': np.__version__}, sort_keys=True)
    return hashlib.sha256((implementation + config).encode()).hexdigest()


def write_filter_checkpoint(directory, source, *, recovered_after_failure=False):
    directory, source = Path(directory), Path(source)
    manifest = {'source_sha256': file_sha256(source), 'filter_fingerprint': filter_fingerprint(),
                'recovered_after_failure': recovered_after_failure,
                'files_sha256': {p.name: file_sha256(p) for p in directory.glob('filtered_*_Dataset-1.csv')}}
    manifest['files_sha256']['filter_summary.json'] = file_sha256(directory / 'filter_summary.json')
    (directory / 'filter_checkpoint.json').write_text(json.dumps(manifest, indent=2))
    return manifest


def build(flowchart_path, output_dir, seed, *, filtered_cache=None):
    """Publish only after all author tasks finish; validation may exhaust below10k."""
    source, out = Path(flowchart_path), Path(output_dir)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}; use a new run directory')
    staging = out.with_name(out.name + '.partial')
    staging.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    if filtered_cache:
        cached = Path(filtered_cache)
        manifest = json.loads((cached / 'filter_checkpoint.json').read_text())
        if manifest['source_sha256'] != file_sha256(source) or manifest['filter_fingerprint'] != filter_fingerprint():
            raise ValueError('Filtered cache input/implementation/configuration mismatch')
        for name, expected in manifest['files_sha256'].items():
            if file_sha256(cached / name) != expected:
                raise ValueError('Filtered cache output checksum mismatch: ' + name)
        stats = json.loads((cached / 'filter_summary.json').read_text())
        splits = {split: pd.read_csv(cached / f'filtered_{split}_Dataset-1.csv', index_col=0,
                                     dtype={c: str for c in CATEGORIES}) for split in PROJECTS}
        stats['filtered_cache'] = str(cached)
        for name in manifest['files_sha256']:
            shutil.copyfile(cached / name, staging / name)
        shutil.copyfile(cached / 'filter_checkpoint.json', staging / 'filter_checkpoint.json')
    else:
        raw = pd.read_csv(source)
        splits, stats = filter_functions(raw)
        del raw
        (staging / 'filter_summary.json').write_text(json.dumps(stats, indent=2))
        for split, frame in splits.items():
            frame.to_csv(staging / f'filtered_{split}_Dataset-1.csv')
        manifest = write_filter_checkpoint(staging, source)
    print(json.dumps(stats, indent=2), flush=True)
    rng = random.Random(seed)
    jobs = [('validation', VALIDATION_TASKS, False, 1), ('testing', TEST_TASKS, False, 1),
            ('testing', RANK_TASKS, True, 100)]
    selected_test = set()
    stats['actual_pair_counts'] = {}
    for split, tasks, rank, negatives in jobs:
        (positive, negative), selected = generate_tasks(splits[split], tasks, rng,
            exhaustive=split == 'validation', num_negatives=negatives)
        stats['actual_pair_counts'][f'{split}_{"ranking" if rank else "similarity"}'] = {
            'positive': positive.groupby('db_type').size().to_dict(),
            'negative': negative.groupby('db_type').size().to_dict()}
        directory = staging / 'pairs' / split
        directory.mkdir(parents=True, exist_ok=True)
        for label, frame in [('pos', positive), ('neg', negative)]:
            frame.to_csv(directory / f'{label}_{"rank_" if rank else ""}{split}_Dataset-1.csv')
        if split == 'validation':
            splits[split] = splits[split].iloc[list(selected)].reset_index(drop=True)
        else:
            selected_test |= selected
    splits['testing'] = splits['testing'].iloc[list(selected_test)].reset_index(drop=True)
    for split, frame in splits.items():
        frame.to_csv(staging / f'{split}_Dataset-1.csv')
        selection = defaultdict(list)
        for path, address in frame[['idb_path', 'fva']].itertuples(index=False, name=None):
            selection[path].append(int(address, 16))
        directory = staging / 'features' / split
        directory.mkdir(parents=True, exist_ok=True)
        # Deterministic JSON order; values represent the same upstream sets.
        selection = {p: sorted(set(a)) for p, a in sorted(selection.items())}
        (directory / f'selected_{split}_Dataset-1.json').write_text(json.dumps(selection))
    shutil.copyfile(source, staging / 'features' / 'flowchart_Dataset-1.csv')
    stats.update({'selected_functions': {s: len(f) for s, f in splits.items()},
                  'task_counts': {'validation': VALIDATION_TASKS, 'testing': TEST_TASKS, 'ranking': RANK_TASKS},
                  'ranking_negatives_per_positive': 100, 'rng_final_state': rng.getstate(),
                  'seed': seed, 'seed_provenance': 'execution seed; upstream notebook does not specify one',
                  'input_sha256': manifest['source_sha256'],
                  'python': sys.version, 'pandas': pd.__version__, 'numpy': np.__version__,
                  'elapsed_seconds': time.monotonic() - started})
    (staging / 'protocol_manifest.json').write_text(json.dumps(stats, indent=2))
    staging.rename(out)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--flowchart', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--filtered-cache', help='Checksummed filter checkpoint from a prior run')
    parser.add_argument('--seed', type=int, required=True,
                        help='Explicit reproduction seed (author notebook has no fixed seed)')
    args = parser.parse_args()
    print(json.dumps(build(args.flowchart, args.output, args.seed, filtered_cache=args.filtered_cache), indent=2))


if __name__ == '__main__':
    main()
