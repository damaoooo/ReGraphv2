#!/usr/bin/env python3
"""Deterministic, resumable wrapper around unchanged author random-walk routines.

The upstream Pool reseeds Python's RNG after fork and assigns IDs in completion
order. This explicitly uses one ordered stream seeded 11. It is a reproducibility
behavior correction, not a claim of bitwise equality to a legacy Pool execution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import multiprocessing
from collections import Counter
import hashlib
import json
import logging
import os
from pathlib import Path
import pickle
from queue import Queue
import random
import time

import i2v_preprocessing as author


def atomic_pickle(path,value):
    temporary=path.with_suffix('.partial')
    with temporary.open('wb') as f:
        pickle.dump(value,f,protocol=4)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def advance_rng(path, config):
    """Replay only author CFG choices to derive the next file's RNG state.

    A global serial RNG cannot be split by seeding each worker independently.
    This cheap planning pass keeps exactly the old random.sample/choice calls;
    instruction expansion/counting and cache serialization run in processes.
    """
    with path.open() as f:
        data = json.load(f)
    functions = data[next(iter(data))]
    for fva, function in functions.items():
        if fva == 'arch':
            continue
        if (any(not isinstance(node, int) for node in function['nodes'])
                and os.environ.get('PYTHONHASHSEED') in (None, 'random')):
            raise ValueError('String CFG nodes require fixed PYTHONHASHSEED for spawn replay')
        graph = author.generate_CFG(function['nodes'], function['edges'])
        author.generate_random_walks(graph, config['num_rwalks'] - 1,
                                     config['max_walk_len'])


def build_cache(path, saved, key, config, state, expected_next):
    author.log = logging.getLogger("i2v-preprocessing-worker")
    random.setstate(state)
    counts, functions = Queue(), Queue()
    author.worker_func(counts, functions, str(path), config)
    next_rng = random.getstate()
    if expected_next is not None and next_rng != expected_next:
        raise ValueError('RNG planning differs from author worker')
    entry = {'key': key, 'counts': counts.get_nowait(),
             'functions': functions.get_nowait(), 'next_rng': next_rng}
    atomic_pickle(saved, entry)
    return os.getpid()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preprocess(inputdir,outputdir,vocabulary=None,workers=1):
    author.log = logging.getLogger("i2v-preprocessing-serial")
    start=time.monotonic()
    inputdir,outputdir=Path(inputdir),Path(outputdir)
    outputdir.mkdir(parents=True,exist_ok=True)
    cache=outputdir/'walk_cache'
    cache.mkdir(exist_ok=True)
    files=sorted(inputdir.glob('*.json'))
    if not files:
        raise ValueError('No input JSON files')
    config={'model':'a2v','num_rwalks':10,'max_walk_len':500,'max_walk_tokens':50000,
            'min_frequency':3}
    if workers < 1:
        raise ValueError('workers must be positive')
    # A completion marker must never survive a failed/interrupted rebuild.
    if (outputdir/'complete.json').exists():
        (outputdir/'complete.json').unlink()
    random.seed(11)
    counter=Counter()
    cache_paths=[]
    pending=deque()
    worker_pids=set()
    pool = (ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn')) if workers > 1 else None)

    def consume(item):
        number, path, saved, future = item
        if future is not None:
            worker_pids.add(future.result())
        with saved.open('rb') as f:
            entry = pickle.load(f)
        counter.update(entry['counts'])
        print('processed %d/%d %s'%(number+1,len(files),path.name),flush=True)

    try:
        for number,path in enumerate(files):
            digest=file_digest(path)
            state=random.getstate()
            key=hashlib.sha256(json.dumps([str(path),digest,config,state],sort_keys=True).encode()).hexdigest()
            saved=cache/(key+'.pkl')
            future=None
            if saved.exists():
                with saved.open('rb') as f:
                    entry=pickle.load(f)
                if entry['key']!=key:
                    raise ValueError('Cache identity mismatch')
                random.setstate(entry['next_rng'])
                del entry
            elif pool is None:
                worker_pids.add(build_cache(path,saved,key,config,state,None))
            else:
                advance_rng(path, config)
                future=pool.submit(build_cache,path,saved,key,config,state,random.getstate())
            cache_paths.append(saved)
            pending.append((number,path,saved,future))
            # Bounded tasks and disk-backed results, never an unbounded queue of walks.
            if len(pending) >= workers:
                consume(pending.popleft())
        while pending:
            consume(pending.popleft())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    if vocabulary:
        selected=author.load_vocabulary_from_file(str(vocabulary))
    else:
        selected,dropped,filtered=author.select_tokens(counter,config['min_frequency'],None)
        # Ordering of files is fixed; vocabulary membership and counts retain author semantics.
        author.save_vocabulary_to_file(selected,str(outputdir/'vocabulary.csv'))
        author.save_vocabulary_to_file(sorted(dropped),str(outputdir/'vocabulary_dropped.csv'))
        author.save_counter_dict_to_file(filtered,str(outputdir/'counter_dict.json'))
    id2func,func2id={},{}
    temporary=outputdir/'random_walks_a2v.csv.partial'
    with temporary.open('w') as f:
        f.write('func_id,random_walk\n')
        for path in cache_paths:
            with path.open('rb') as p:entry=pickle.load(p)
            author.save_rwalks_to_file_inner(True,50000,entry['functions'],id2func,func2id,
                                              f,selected,len(id2func))
    temporary.replace(outputdir/'random_walks_a2v.csv')
    (outputdir/'id2func.json').write_text(json.dumps(id2func))
    summary={'functions':len(id2func),'binaries':len(files),'seed':11,'workers':workers,'worker_pids':sorted(worker_pids),
             'config':config,'input_keys':[p.stem for p in cache_paths],
             'wall_seconds':time.monotonic()-start,'behavior':'ordered author workers; exact serial RNG replay'}
    marker=outputdir/'complete.json.partial'
    marker.write_text(json.dumps(summary,indent=2))
    marker.replace(outputdir/'complete.json')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('-i','--inputdir',required=True)
    parser.add_argument('-o','--outputdir',required=True)
    parser.add_argument('-v','--vocabulary')
    parser.add_argument('-w','--workers',type=int,default=1)
    args=parser.parse_args()
    print(json.dumps(preprocess(args.inputdir,args.outputdir,args.vocabulary,args.workers),sort_keys=True))
