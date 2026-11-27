"""Epoch-boundary training continuation with matching optimizer and sampler state.

Sidecars are local trusted pickle files, never downloaded model metadata.
A completed sidecar is the commit marker; a newer uncommitted TF checkpoint
is ignored after an interrupted save.
"""
import hashlib
import json
import os
import pickle
import random
import numpy as np


def fingerprint(config):
    source = os.environ.get('RELL_INPUT_FINGERPRINT')
    if not source:
        raise RuntimeError('RELL_INPUT_FINGERPRINT must identify the verified input and preprocessing manifest')
    payload = {'config':config, 'input_fingerprint':source, 'format_version':1}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()


def save_state(path, checkpoint, config, sampler, next_epoch, iteration, best_auc):
    state={'fingerprint':fingerprint(config), 'checkpoint':checkpoint,
           'next_epoch':next_epoch,'iteration':iteration,'best_auc':best_auc,
           'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
           'sampler_rng':sampler._random.getstate()}
    temporary=path+'.partial'
    with open(temporary,'wb') as stream:
        pickle.dump(state,stream,protocol=4)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary,path)


def restore_state(path, config, sampler, saver, session):
    with open(path,'rb') as stream:
        state=pickle.load(stream)
    if state['fingerprint'] != fingerprint(config):
        raise RuntimeError('Resume input/configuration fingerprint mismatch')
    saver.restore(session,state['checkpoint'])
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    sampler._random.setstate(state['sampler_rng'])
    # Reset only generator control flow, not RNG: it is an infinite stream of
    # iid sampled pairs, with no cross-pair state other than the local RNG.
    sampler._get_next_pair_it=sampler._get_next_pair()
    return state
