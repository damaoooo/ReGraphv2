if __name__ != "__main__":
    import pytest
    pytest.skip("Executed inside the dedicated CPU model container", allow_module_level=True)

"""Actual author loaders/train/eval/inference, with test-only two-batch epochs.

Interrupt after committing epoch one; resume must exactly equal uninterrupted
training including optimizer tensors and the next sampler RNG state. Synthetic
labels and small budgets are quality gates, never formal experiment results.
"""
import copy
import importlib
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from contextlib import nullcontext
import time
from types import SimpleNamespace
import numpy as np
import pandas as pd
import tensorflow as tf

kind,code=sys.argv[1:3]
fixture=Path(sys.argv[3]) if len(sys.argv)>3 else None
sys.path.insert(0,code)
from core.config import get_config
if kind=='gmn':
    module=importlib.import_module('core.gnn_model')
    cls=module.GNNModel
    from core.graph_factory_training import GraphFactoryTraining as Factory
else:
    module=importlib.import_module('core.s2v_model')
    cls=module.S2VModel
    from core.pair_factory_training import PairFactoryTraining as Factory
original_init=Factory.__init__
def small_init(self,*args,**kwargs):
    original_init(self,*args,**kwargs)
    self._num_batches_in_epoch=2
    self._num_pairs_in_epoch=self._batch_size
Factory.__init__=small_init
os.environ['RELL_INPUT_FINGERPRINT']='real-input-smoke-'+fixture.name if fixture else 'synthetic-endtoend-fixture-v1'

if fixture:
    persistent=fixture/('gate-'+kind+'-'+str(time.time_ns()));persistent.mkdir()
with (nullcontext(str(persistent)) if fixture else tempfile.TemporaryDirectory()) as tmp:
    root=Path(tmp)
    args=SimpleNamespace(dataset='one',outputdir=tmp,featuresdir=tmp,checkpointdir=tmp,
        num_epochs=2,model_type='matching',training_mode='pair',features_type='opc',
        network_type='annotations',max_num_vertices=200 if fixture else 3,random_embeddings=False,
        trainable_embeddings=False,embedding_matrix='/unused',max_instructions=200)
    base=get_config(args);base['batch_size']=2;base['training']['print_after']=1
    features={'fixture':{}}
    rows=[]
    for n in range(6):
        address='0x%x'%(n+1)
        feat={'graph':'0;1::1;2::1;1::3::3','opc':'0;1;2::%d;%d;%d::1;2;3::3::200'%(n,n+1,n+2)}
        if kind!='gmn':feat={'adj_mat':feat['graph'],'features_mat':feat['opc']}
        features['fixture'][address]=feat
        rows.append({'idb_path':'fixture','fva':address,'func_name':'function%d'%(n//2)})
    pos=pd.DataFrame([{'idb_path_1':'fixture','fva_1':'0x1','idb_path_2':'fixture','fva_2':'0x2','db_type':'XM'}]*2)
    neg=pos.copy();neg['fva_2']='0x3'
    if fixture:
        features=json.loads((fixture/('gmn.json' if kind=='gmn' else 's2v.json')).read_text())
        rows=pd.read_csv(fixture/'train.csv').to_dict('records')
        pos=pd.read_csv(fixture/'pos.csv');neg=pd.read_csv(fixture/'neg.csv')
    (root/'features.json').write_text(json.dumps(features))
    pd.DataFrame(rows).to_csv(root/'train.csv')
    pos.to_csv(root/'pos.csv');neg.to_csv(root/'neg.csv')
    base['training']['df_train_path']=str(root/'train.csv')
    feature_path=str(root/'features.json')
    if kind!='gmn':feature_path={'opc':feature_path}
    base['training']['features_train_path']=feature_path
    base['validation']={'positive_path':str(root/'pos.csv'),'negative_path':str(root/'neg.csv'),
                        'features_validation_path':feature_path}
    base['testing']={'features_testing_path':feature_path,'full_tests_inputs':[str(root/'pos.csv'),str(root/'neg.csv')],
                     'full_tests_outputs':[str(root/'pos_sim.csv'),str(root/'neg_sim.csv')]}
    configs=[]
    for name in ['uninterrupted','resumed']:
        c=copy.deepcopy(base);c['checkpoint_dir']=str(root/name);(root/name).mkdir();configs.append(c)
    cls(copy.deepcopy(configs[0])).model_train(False)
    original_save=module.save_state
    def interrupted_save(*args,**kwargs):
        original_save(*args,**kwargs)
        raise InterruptedError('test interruption after completed epoch')
    module.save_state=interrupted_save
    interrupted=cls(copy.deepcopy(configs[1]))
    try:
        interrupted.model_train(False)
    except InterruptedError:
        interrupted._session.close()
    else:
        raise AssertionError('interruption did not happen')
    module.save_state=original_save
    cls(copy.deepcopy(configs[1])).model_train(True)
    readers=[tf.train.NewCheckpointReader(tf.train.latest_checkpoint(c['checkpoint_dir'])) for c in configs]
    assert readers[0].get_variable_to_shape_map()==readers[1].get_variable_to_shape_map()
    for name in readers[0].get_variable_to_shape_map():
        np.testing.assert_array_equal(readers[0].get_tensor(name),readers[1].get_tensor(name))
    states=[]
    for c in configs:
        f=next(Path(c['checkpoint_dir']).glob('*.training-state.pkl'))
        states.append(pickle.loads(f.read_bytes()))
    assert states[0]['sampler_rng']==states[1]['sampler_rng']
    assert states[0]['iteration']==states[1]['iteration']==4
    assert states[0]['next_epoch']==states[1]['next_epoch']==2
    # Exercise production restore-for-inference and output CSV pair scores.
    cls(copy.deepcopy(configs[1])).model_test()
    for filename in ['pos_sim.csv','neg_sim.csv']:
        scores=pd.read_csv(root/filename)
        assert len(scores)==2 and np.isfinite(scores['sim']).all()
    print('MODEL_GATE_RESULT '+json.dumps({'model':kind,'synthetic_only':not bool(fixture),
          'input_variant':fixture.name if fixture else None,'formal_result':False,
          'actual_loader_train_validation_inference':True,'epoch_resume_all_variables_exact':True,
          'sampler_rng_exact':True,'training_steps':4,'inference_pairs':4}))
