"""Execute unchanged upstream notebook code cells as the reference oracle."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import chain, product
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest
from tqdm import tqdm

from rell.protocol import (CATEGORIES, PairSampler, TASKS_DICT, compilation_variables,
                           filter_functions, pairs_to_frames)

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / 'DBs/Dataset-1/Dataset-1 creation.ipynb'


def reference():
    cells = json.loads(NOTEBOOK.read_text())['cells']
    env = {'pd': pd, 'np': np, 'random': random.Random(),
           'tqdm': lambda *args, **kwargs: tqdm(*args, **kwargs, disable=True), 'chain': chain}
    from collections import defaultdict
    env['defaultdict'] = defaultdict
    for index in [3, 4, 19, 20, 21]:
        exec(''.join(cells[index]['source']), env)
    return env


def sample_frame():
    rows = []
    for library, fname, arch, bit, compiler, opt in product(
            ['a', 'b'], ['f0', 'f1', 'f2'], ['x', 'arm'], ['32', '64'], ['gcc', 'clang'], ['O0', 'O2']):
        version = 'gcc_5' if compiler == 'gcc' else '7'
        i = len(rows)
        rows.append(['nmap', library, arch, bit, compiler, version, opt,
                     f'binary{i}', hex(i + 1), fname])
    return pd.DataFrame(rows, columns=CATEGORIES + ['idb_path', 'fva', 'func_name'])


@pytest.mark.parametrize('task', ['arch', 'bit', 'comp', 'opt', 'XA', 'XA+XO', 'XC', 'XC+XB', 'XM', 'XO'])
@pytest.mark.parametrize('negatives', [1, 3])
def test_random_sampler_matches_notebook_draw_for_draw(task, negatives):
    frame = sample_frame()
    env = reference()
    env['random'].seed(123)
    rng = random.Random(123)
    expected = env['create_similarity_pairs_random_version'](frame, 12, task, negatives)
    actual = PairSampler(frame, rng).generate(12, task, num_negatives=negatives)
    assert actual == expected
    assert rng.getstate() == env['random'].getstate()


@pytest.mark.parametrize('task', ['XA', 'XC', 'XC+XB', 'XM'])
def test_exhaustive_validation_matches_notebook(task):
    frame = sample_frame()
    env = reference()
    env['random'].seed(456)
    rng = random.Random(456)
    expected = env['create_similarity_pairs'](frame, 13, task)
    actual = PairSampler(frame, rng).generate(13, task, exhaustive=True)
    assert actual == expected
    assert rng.getstate() == env['random'].getstate()


def test_pair_conversion_matches_notebook():
    frame = sample_frame()
    env = reference()
    data = {'XA': {'pos': [(0, 10), (2, 12)], 'neg': [(0, 18), (2, 19)]}}
    actual, expected = pairs_to_frames(frame, data), env['convert_dicts_into_dataframes'](frame, data)
    for a, e in zip(actual, expected):
        pd.testing.assert_frame_equal(a, e)


def flowchart():
    rows = []
    for project in ['openssl', 'zlib', 'nmap']:
        for fname in ['shared_all', f'{project}_unique', f'{project}_singleton', 'shared_val_test']:
            if fname == 'shared_val_test' and project == 'openssl':
                continue
            for optimization in ['O0', 'O2']:
                if fname.endswith('singleton') and optimization == 'O2':
                    continue
                i = len(rows)
                rows.append({'idb_path': f'IDBs/Dataset-1/{project}/x86-gcc-5-{optimization}_{project}.i64',
                             'fva': hex(i + 1), 'func_name': fname, 'bb_num': 5,
                             'bb_list': '[1;2;3;4;5]', 'hashopcodes': str(i)})
    rows.append(dict(rows[0], fva='0xaaa', bb_num=4, hashopcodes='boundary'))
    rows.append(dict(rows[1], fva='0xbbb', func_name='dedup'))
    return pd.DataFrame(rows)


def test_all_filters_match_actual_notebook_cells():
    raw = flowchart()
    cells = json.loads(NOTEBOOK.read_text())['cells']
    env = reference()
    env['df'] = raw.copy()
    with redirect_stdout(StringIO()):
        for index in range(10, 17):
            exec(''.join(cells[index]['source']), env)
    actual, stats = filter_functions(raw)
    for split, name in [('training', 'df_training'), ('validation', 'df_validation'), ('testing', 'df_test')]:
        pd.testing.assert_frame_equal(actual[split], env[name])
    assert stats['after_minimum_5_blocks'] == len(raw) - 1
    assert stats['after_global_hash_deduplication'] == len(raw) - 2
    assert not set(actual['training'].func_name) & set(actual['validation'].func_name)
    assert not set(actual['testing'].func_name) & set(actual['validation'].func_name)
    assert not any(f.endswith('singleton') for frame in actual.values() for f in frame.func_name)


def test_source_metadata_is_separate_from_target_architecture():
    raw = flowchart()
    for column, value in zip(CATEGORIES, ['nmap', 'lib', 'arm', '32', 'gcc', 'gcc_5', 'O0']):
        raw[column] = value
    raw['target_arch'] = 'x86'
    out, _ = filter_functions(raw)
    assert set(out['testing'].arch) == {'arm'}
    assert set(out['testing'].target_arch) == {'x86'}


def test_global_first_hash_retains_input_order():
    raw = flowchart()
    a = raw.iloc[0].copy()
    b = a.copy()
    b['fva'] = '0xdddd'
    # Compare function membership under first-keep behavior before singleton removal.
    baseline, _ = filter_functions(pd.concat([pd.DataFrame([a, b]), raw.iloc[1:]], ignore_index=True))
    assert '0xdddd' not in set(baseline['validation'].fva) | set(baseline['training'].fva) | set(baseline['testing'].fva)


@pytest.mark.parametrize('mutation', ['null', 'duplicate', 'unknown_project', 'partial_metadata'])
def test_invalid_identity_fails(mutation):
    raw = flowchart()
    if mutation == 'null': raw.loc[0, 'func_name'] = None
    elif mutation == 'duplicate': raw = pd.concat([raw, raw.iloc[:1]], ignore_index=True)
    elif mutation == 'unknown_project': raw.loc[0, 'idb_path'] = raw.loc[0, 'idb_path'].replace('openssl', 'unknown')
    else: raw['arch'] = 'arm'
    with pytest.raises(ValueError): filter_functions(raw)


def test_impossible_request_is_rejected_instead_of_looping():
    with pytest.raises(ValueError, match='only'):
        PairSampler(sample_frame(), random.Random(0)).generate(100000000, 'XA')
    with pytest.raises(ValueError, match='only'):
        PairSampler(sample_frame(), random.Random(0)).generate(1, 'ver')


def test_replay_is_independent_of_previous_rng_global_state():
    frame = sample_frame()
    a = PairSampler(frame, random.Random(5)).generate(10, 'XM')
    random.seed(999)
    b = PairSampler(frame, random.Random(5)).generate(10, 'XM')
    assert a == b
    assert all(frame.iloc[x].func_name != frame.iloc[y].func_name for x, y in a[1])
    assert len({tuple(sorted(x)) for x in a[0]}) == len(a[0])


def test_ambiguous_paths_rejected():
    with pytest.raises(ValueError): compilation_variables('/tmp/arm32-gcc-5-O0_lib.i64')
    assert compilation_variables('IDBs/Dataset-1/nmap/mips64-gcc-5-O0_ncat.i64')[2:4] == ['mips', '64']


def test_exhaustive_validation_exhaustion_is_author_semantics():
    from rell.protocol import generate_tasks
    frame = sample_frame()
    env = reference()
    env['random'].seed(11)
    expected = env['create_similarity_pairs'](frame, 100000, 'XA')
    (positive, negative), _ = generate_tasks(frame, {'XA': 100000}, random.Random(11), exhaustive=True)
    assert len(positive) == len(expected[0]) < 100000
    assert len(negative) == len(expected[1])


def test_filter_checkpoint_detects_tampering(tmp_path):
    from rell.protocol import build, write_filter_checkpoint
    source = tmp_path / 'flowchart.csv'
    flowchart().to_csv(source, index=False)
    cached = tmp_path / 'cached'
    cached.mkdir()
    frames, summary = filter_functions(flowchart())
    for split, frame in frames.items(): frame.to_csv(cached / f'filtered_{split}_Dataset-1.csv')
    (cached / 'filter_summary.json').write_text(json.dumps(summary))
    write_filter_checkpoint(cached, source)
    with (cached / 'filtered_training_Dataset-1.csv').open('a') as stream: stream.write('\n')
    with pytest.raises(ValueError, match='checksum mismatch'):
        build(source, tmp_path / 'out', 11, filtered_cache=cached)
