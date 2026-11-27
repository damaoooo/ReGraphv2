"""Audit author Dataset-1 tables and score freshly computed model features.

This does not consume the authors' saved model scores or present them as a run.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd

from .evaluation import FeatureScorer, KEYS, attach_scores, auc_metrics, ranking_metrics
from .protocol import CATEGORIES, PROJECTS, RANK_TASKS, TASKS_DICT, TEST_TASKS, VALIDATION_TASKS


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_table(path):
    frame = pd.read_csv(path)
    return frame.drop(columns=[x for x in frame if x.startswith('Unnamed:')])


def audit_dataset(root, *, enforce_release_counts=False, report_only=False):
    """Validate exact author eligibility/counts without resampling any pair.

    enforce_release_counts concerns the published original release only; the
    function-count constants do not apply to fresh IDA or recompiled input.
    """
    root = Path(root)
    splits, result = {}, {'dataset_root': str(root), 'files': {}, 'splits': {}, 'pair_sets': {}}
    result['issues'] = []
    def discrepancy(message):
        result['issues'].append(message)
        if not report_only:
            raise ValueError(message)
    expected_functions = {'training': (256625, 2978), 'validation': (12736, 859), 'testing': (522003, 919)}
    for split, projects in PROJECTS.items():
        path = root / f'{split}_Dataset-1.csv'
        df = read_table(path)
        required = CATEGORIES + ['idb_path', 'fva', 'func_name', 'bb_num', 'hashopcodes']
        if set(required) - set(df):
            raise ValueError(f'{split}: missing identity/compilation fields')
        if df[required].isna().any().any() or df.duplicated(['idb_path', 'fva']).any():
            raise ValueError(f'{split}: null identity or duplicate primary key')
        if not set(df.project) <= set(projects) or not (df.bb_num >= 5).all():
            raise ValueError(f'{split}: project split or minimum basic-block violation')
        if (df.groupby(['library', 'func_name']).size() < 2).any() and split == 'training':
            discrepancy('Training singleton violates author filter')
        actual = (len(df), df.idb_path.nunique())
        if enforce_release_counts and actual != expected_functions[split]:
            raise ValueError(f'{split}: release count mismatch {actual} != {expected_functions[split]}')
        splits[split] = df
        result['splits'][split] = {'functions': actual[0], 'binaries': actual[1]}
        result['files'][str(path.relative_to(root))] = sha256(path)
    for a, b in [('training', 'validation'), ('training', 'testing'), ('validation', 'testing')]:
        if set(splits[a].func_name) & set(splits[b].func_name):
            overlap = sorted(set(splits[a].func_name) & set(splits[b].func_name))
            discrepancy(f'Function-name leakage between {a} and {b}: {overlap}')
    hashes = pd.concat([df.hashopcodes for df in splits.values()], ignore_index=True)
    if hashes.duplicated().any():
        discrepancy(f'Global opcode hash duplication after author filter: {int(hashes.duplicated().sum())} repeated rows')
    used = {'validation': set(), 'testing': set()}
    for split, rank, tasks, nneg in [
            ('validation', False, VALIDATION_TASKS, 1),
            ('testing', False, TEST_TASKS, 1),
            ('testing', True, RANK_TASKS, 100)]:
        index = splits[split].set_index(['idb_path', 'fva'])
        pos = neg = None
        for kind in ['pos', 'neg']:
            name = f'{kind}_{"rank_" if rank else ""}{split}_Dataset-1.csv'
            path = root / 'pairs' / split / name
            frame = read_table(path)
            needed = KEYS + ['func_name_1', 'func_name_2', 'db_type']
            if set(needed) - set(frame) or frame[needed].isna().any().any():
                raise ValueError(f'{name}: missing/null pair fields')
            counts = frame.groupby('db_type').size().to_dict()
            expected = {t: n * (nneg if kind == 'neg' else 1) for t, n in tasks.items()}
            valid_counts = counts == expected
            if split == 'validation' and not enforce_release_counts:
                valid_counts = set(counts) == set(expected) and all(0 < counts[t] <= expected[t] for t in counts)
            if not valid_counts:
                discrepancy(f'{name}: author task count mismatch {counts} != {expected}')
            left_keys = pd.MultiIndex.from_frame(frame[['idb_path_1', 'fva_1']])
            right_keys = pd.MultiIndex.from_frame(frame[['idb_path_2', 'fva_2']])
            if not left_keys.isin(index.index).all() or not right_keys.isin(index.index).all():
                raise ValueError(f'{name}: selected-function coverage is incomplete')
            used[split].update(left_keys.tolist())
            used[split].update(right_keys.tolist())
            left = index.reindex(left_keys).reset_index(drop=True)
            right = index.reindex(right_keys).reset_index(drop=True)
            if not (left.func_name.to_numpy() == frame.func_name_1.to_numpy()).all() or not (
                    right.func_name.to_numpy() == frame.func_name_2.to_numpy()).all():
                raise ValueError(f'{name}: pair name differs from selected-function label')
            if (left_keys == right_keys).any():
                discrepancy(f'{name}: self pair')
            if kind == 'pos':
                if not ((left.func_name == right.func_name) & (left.library == right.library)).all():
                    bad = ~((left.func_name == right.func_name) & (left.library == right.library))
                    discrepancy(f'{name}: invalid positive group in {int(bad.sum())} pairs; first={frame.loc[bad].iloc[0].to_dict()}')
                for task in tasks:
                    if task == 'XM':
                        continue
                    rows = frame.db_type == task
                    equal = left.loc[rows, CATEGORIES].to_numpy() == right.loc[rows, CATEGORIES].to_numpy()
                    if not np.all(equal == np.asarray(TASKS_DICT[task], dtype=bool)):
                        violations = {c: int(np.count_nonzero(equal[:, i] != TASKS_DICT[task][i])) for i, c in enumerate(CATEGORIES)}
                        violations = {c: n for c, n in violations.items() if n}
                        discrepancy(f'{name}: {task} compilation constraint violation counts {violations}')
                pos = frame
            else:
                if (left.func_name == right.func_name).any():
                    discrepancy(f'{name}: negative shares positive name')
                neg = frame
            # Unordered duplicates are forbidden within each task by both samplers.
            seen, repeated = set(), defaultdict(int)
            for a, b, task in zip(left_keys, right_keys, frame.db_type):
                pair = (task, tuple(sorted((a, b))))
                if pair in seen:
                    repeated[task] += 1
                seen.add(pair)
            for task, count in repeated.items():
                discrepancy(f'{name}: {count} repeated unordered pairs in task {task}')
            result['files'][str(path.relative_to(root))] = sha256(path)
            result['pair_sets'][name] = {'rows': len(frame), 'tasks': counts}
        if split == 'validation' and pos.groupby('db_type').size().to_dict() != neg.groupby('db_type').size().to_dict():
            discrepancy('Validation exhaustive positive/negative counts differ')
        if rank:
            # Uses synthetic zero scores solely for structural eligibility check.
            # This result is deliberately discarded and never recorded as metrics.
            try:
                ranking_metrics(pos.assign(sim=0.0), neg.assign(sim=0.0))
                result['ranking_structure'] = {task: {
                    'positive_pairs': int((pos.db_type == task).sum()),
                    'distinct_anchors': int(pos.loc[pos.db_type == task, ['idb_path_1', 'fva_1']].drop_duplicates().shape[0]),
                    'negatives_per_anchor': 100, 'candidate_pool': 101,
                    'repeated_anchors': 0, 'positive_negative_conflicts': 0
                } for task in tasks}
            except ValueError as error:
                discrepancy('Ranking structural failure: ' + str(error))
    for split, keys in used.items():
        if keys != set(splits[split][['idb_path', 'fva']].itertuples(index=False, name=None)):
            discrepancy(f'{split}: selected function set differs from exact pair endpoints')
    for split, frame in splits.items():
        path = root / 'features' / split / f'selected_{split}_Dataset-1.json'
        if path.exists():
            selection = json.loads(path.read_text())
            keys = {(p, hex(a)) for p, addresses in selection.items() for a in addresses}
            if keys != set(frame[['idb_path', 'fva']].itertuples(index=False, name=None)):
                raise ValueError(f'{split}: selected JSON/CSV mismatch')
            result['files'][str(path.relative_to(root))] = sha256(path)
    result['status'] = 'passed' if not result['issues'] else 'discrepancies'
    result['release_counts_enforced'] = enforce_release_counts
    return result


def load_features(paths, method):
    tables, header_rows, provenance = [], 0, {}
    for path in paths:
        path = Path(path)
        df = pd.read_csv(path, dtype=str)
        keys = ['idb_path', 'fva'] if method == 'asm2vec' else ['path', 'address']
        headers = (df[keys[0]] == keys[0]) & (df[keys[1]] == keys[1])
        header_rows += int(headers.sum())
        df = df[~headers].copy()
        tables.append(df)
        provenance[str(path)] = sha256(path)
    return pd.concat(tables, ignore_index=True), header_rows, provenance


def score_dataset(dataset, feature_paths, method, configuration, output, *, release=False):
    """Run actual feature comparisons on all prescribed original pair sets."""
    output, dataset = Path(output), Path(dataset)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    staging = output.with_name(output.name + '.partial')
    staging.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    audit = audit_dataset(dataset, enforce_release_counts=release)
    (staging / 'dataset_audit.json').write_text(json.dumps(audit, indent=2))
    features, headers, hashes = load_features(feature_paths, method)
    scorer = FeatureScorer(features, method)
    feature_count = len(features)
    del features
    preprocessing_seconds = time.monotonic() - start
    durations, score_frames, pair_frames = {}, {}, {}
    for rank in [False, True]:
        for kind in ['pos', 'neg']:
            name = f'{kind}_{"rank_" if rank else ""}testing_Dataset-1.csv'
            pairs = read_table(dataset / 'pairs' / 'testing' / name)
            before = time.monotonic()
            scores = scorer.score(pairs)
            durations[name] = time.monotonic() - before
            scores.to_csv(staging / name, index=False)
            pair_frames[kind, rank] = pairs
            score_frames[kind, rank] = scores
    metrics = []
    for rank, compute in [(False, auc_metrics), (True, ranking_metrics)]:
        pos = attach_scores(pair_frames['pos', rank], score_frames['pos', rank])
        neg = attach_scores(pair_frames['neg', rank], score_frames['neg', rank])
        frame = compute(pos, neg)
        frame['method'] = method
        frame['configuration'] = configuration
        frame['metric_family'] = 'ranking' if rank else 'similarity'
        metrics.append(frame)
    metrics = pd.concat(metrics, ignore_index=True)
    metrics.to_csv(staging / 'metrics.csv', index=False)
    (staging / 'metrics.json').write_text(metrics.to_json(orient='records', indent=2))
    manifest = {'method': method, 'configuration': configuration,
                'dataset_root': str(dataset), 'feature_files_sha256': hashes,
                'feature_functions': feature_count, 'repeated_header_rows_removed': headers,
                'audit_and_parse_seconds': preprocessing_seconds, 'score_seconds': durations,
                'total_seconds': time.monotonic() - start,
                'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                'result_type': 'computed_from_supplied_features', 'formal_quality_gates': 'external caller responsibility'}
    (staging / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    audit = commands.add_parser('audit')
    audit.add_argument('--dataset', required=True)
    audit.add_argument('--output', required=True)
    audit.add_argument('--release-counts', action='store_true')
    audit.add_argument('--report-only', action='store_true', help='Record filter discrepancies without permitting formal scoring')
    score = commands.add_parser('features')
    score.add_argument('--dataset', required=True)
    score.add_argument('--features', nargs='+', required=True)
    score.add_argument('--method', choices=['catalog1', 'fss', 'asm2vec'], required=True)
    score.add_argument('--configuration', required=True)
    score.add_argument('--output', required=True)
    score.add_argument('--release-counts', action='store_true')
    args = parser.parse_args()
    if args.command == 'audit':
        result = audit_dataset(args.dataset, enforce_release_counts=args.release_counts, report_only=args.report_only)
        Path(args.output).write_text(json.dumps(result, indent=2))
    else:
        result = score_dataset(args.dataset, args.features, args.method, args.configuration, args.output,
                               release=args.release_counts)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
