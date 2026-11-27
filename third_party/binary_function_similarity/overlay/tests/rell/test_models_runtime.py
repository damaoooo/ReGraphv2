"""Container gate for actual author algorithms; never a formal experiment.

Run via python /repo/tests/rell/test_models_runtime.py MODEL /model/code.
TF graph/weights untouched; deterministic float32 comparisons use atol=1e-6.
"""
import argparse
import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['NVIDIA_VISIBLE_DEVICES'] = 'void'


def tensorflow_gate(model_name, code):
    import numpy as np
    import tensorflow as tf
    from tensorflow.python.client import device_lib
    sys.path.insert(0, code)
    tf.reset_default_graph()
    tf.set_random_seed(13)
    rng = np.random.RandomState(12)
    args = SimpleNamespace(dataset='one', outputdir='/tmp', featuresdir='/tmp',
                           checkpointdir='/tmp', num_epochs=16,
                           model_type='matching', training_mode='pair', features_type='opc',
                           network_type='annotations', max_num_vertices=200,
                           random_embeddings=False, trainable_embeddings=False,
                           embedding_matrix='/tmp/unused.npy', max_instructions=200)
    from core.config import get_config
    if model_name.startswith('s2v'):
        args.features_type = 'opc' if model_name == 's2v-opc' else 'numerical'
        args.num_epochs = 5
    config = get_config(args)
    if model_name == 'gmn':
        from core.build_model import build_model
        tensors, ph, model = build_model(config, 200, 1)
        assert type(model).__name__ == 'GraphMatchingNet'
        # 40 independent three-node graphs = the author's batch of 20 pairs.
        n = config['batch_size'] * 2
        labels = np.tile([1, -1], config['batch_size']//2).astype(np.int32)
        features = rng.rand(n*3, 200).astype(np.float32)
        feed = {ph['node_features']: features,
                ph['edge_features']: np.ones((n*2, 1), np.float32),
                ph['from_idx']: np.array([g*3+k for g in range(n) for k in [0, 1]],np.int32),
                ph['to_idx']: np.array([g*3+k for g in range(n) for k in [1, 2]],np.int32),
                ph['graph_idx']: np.repeat(np.arange(n),3).astype(np.int32),
                ph['labels']: labels}
    else:
        from core.s2v_network_annotations import AnnotationsNetwork
        model = AnnotationsNetwork(config)
        tensors, ph = model.tensors, model.placeholders
        n = config['batch_size']
        labels = np.tile([1., -1.], n//2).astype(np.float32)
        features = rng.rand(n,3,config["bb_features_size"]).astype(np.float32)
        feed = {ph['x_1']:features, ph['x_2']:features[::-1],
                ph['adj_1']:np.tile(np.array([[0,1,0],[0,0,1],[0,0,0]],np.float32),(n,1,1)),
                ph['adj_2']:np.tile(np.array([[0,1,1],[0,0,1],[0,0,0]],np.float32),(n,1,1)),
                ph['labels']:labels}
    loss = tensors['metrics']['training']['loss']
    similarity = tensors['metrics']['evaluation']['pair_similarity']
    grads = [g for g in tf.gradients(tf.reduce_sum(loss),tf.trainable_variables()) if g is not None]
    conf = tf.ConfigProto(device_count={'GPU':0}, intra_op_parallelism_threads=1,
                          inter_op_parallelism_threads=1, allow_soft_placement=False)
    devices = device_lib.list_local_devices(session_config=conf)
    assert all(d.device_type != 'GPU' for d in devices)
    saver = tf.train.Saver()  # Includes Adam moments, beta powers, all variables.
    with tempfile.TemporaryDirectory() as tmp, tf.Session(config=conf) as sess:
        sess.run([tf.global_variables_initializer(),tf.local_variables_initializer()])
        before = sess.run(tf.trainable_variables())
        first_loss, sim, gradient = sess.run([loss,similarity,grads],feed)
        assert np.isfinite(first_loss).all() and np.isfinite(sim).all()
        assert all(np.isfinite(g).all() for g in gradient)
        assert any(np.any(g != 0) for g in gradient)
        if model_name.startswith('s2v'):
            np.testing.assert_allclose(first_loss,np.square(sim-labels).sum(),rtol=1e-6)
        else:
            scale = sess.run(tensors['metrics']['training']['graph_vec_scale'],feed)
            # Author squared Euclidean margin loss, plus graph-vector penalty.
            expected = np.maximum(0.,1. - labels*(1.+sim))
            expected += config['training']['graph_vec_regularizer_weight']*.5*scale
            np.testing.assert_allclose(first_loss,expected,rtol=1e-5,atol=1e-6)
        sess.run(tensors['train_step'],feed)
        after = sess.run(tf.trainable_variables())
        assert any(not np.array_equal(a,b) for a,b in zip(before,after))
        saved = sess.run(tf.global_variables())
        saved_similarity = sess.run(similarity,feed)
        checkpoint = saver.save(sess,tmp+'/model')
        # Persist the actual author pair sampler together with the TF checkpoint.
        from random import Random
        import pandas as pd
        try:
            from core.resume_state import save_state, restore_state
        except ImportError:
            import importlib.util
            model_dir = 'GGSNN-GMN' if model_name == 'gmn' else 'GNN-s2v'
            spec = importlib.util.spec_from_file_location('gate_resume',
                    '/repo/Models/'+model_dir+'/NeuralNetwork/core/resume_state.py')
            resume_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(resume_module)
            save_state, restore_state = resume_module.save_state, resume_module.restore_state
        if model_name == 'gmn':
            from core.graph_factory_training import GraphFactoryTraining as Factory
        else:
            from core.pair_factory_training import PairFactoryTraining as Factory
        sampler = Factory.__new__(Factory)
        sampler._random = Random(11)
        sampler._func_name_list = ['alpha','beta','gamma']
        sampler._func_name_dict = {'alpha':{0,1},'beta':{2,3},'gamma':{4,5}}
        sampler._df_func = pd.DataFrame({'idb_path':['a','b']*3,'fva':['0','1','2','3','4','5']})
        def sequence():
            return [[list(left)+list(right) for left,right in sampler._select_random_function_pairs()]
                    for _ in range(100)]
        os.environ['RELL_INPUT_FINGERPRINT'] = 'fixed-gate-input-v1'
        sequence()  # exercise a non-initial sampler state
        save_state(tmp+'/state',checkpoint,config,sampler,3,12000,.8)
        expected_pairs = sequence()
        restored_meta = restore_state(tmp+'/state',config,sampler,saver,sess)
        assert restored_meta['next_epoch'] == 3 and restored_meta['iteration'] == 12000
        assert sequence() == expected_pairs
        os.environ['RELL_INPUT_FINGERPRINT'] = 'wrong-input'
        try:
            restore_state(tmp+'/state',config,sampler,saver,sess)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Mismatched input was accepted for resume')
        os.environ['RELL_INPUT_FINGERPRINT'] = 'fixed-gate-input-v1'

        sess.run(tensors['train_step'],feed)
        saver.restore(sess,checkpoint)
        for a,b in zip(saved,sess.run(tf.global_variables())):
            np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(saved_similarity,sess.run(similarity,feed))
        # Verify restored optimizer leads to the same next update.
        sess.run(tensors['train_step'],feed)
        next_state = sess.run(tf.global_variables())
        saver.restore(sess,checkpoint)
        sess.run(tensors['train_step'],feed)
        for a,b in zip(next_state,sess.run(tf.global_variables())):
            np.testing.assert_array_equal(a,b)
        result = {'model':model_name, 'devices':[d.device_type for d in devices],
                  'initial_loss_mean':float(np.mean(first_loss)),
                  'loss_verified':True,'gradient_nonzero':True,
                  'checkpoint_and_adam_restore_exact':True,
                  'actual_sampler_resume_100_pairs_exact':True,
                  'wrong_resume_input_rejected':True,
                  'trainable_params':sum(int(np.prod(v.shape.as_list())) for v in tf.trainable_variables()),
                  'initial_similarity':sim.tolist()}
    return result


def asm2vec_gate(code):
    import numpy as np
    sys.path.insert(0,code)
    from gensim.models.asm2vec import Asm2Vec, Function, Instruction
    import gensim
    # Real custom instruction/operand model, distinct from Doc2Vec.
    functions = [Function([Instruction('mov',['eax','ebx']),Instruction('add',['eax','1']),
                          Instruction('ret',[]) ]*20,[0]),
                 Function([Instruction('xor',['ecx','ecx']),Instruction('sub',['ecx','2']),
                          Instruction('ret',[]) ]*20,[1])]
    freq = {'mov':100,'eax':200,'ebx':100,'add':100,'1':100,'ret':200,
            'xor':100,'ecx':200,'sub':100,'2':100}
    model = Asm2Vec(None,vector_size=100,window=1,min_count=1,epochs=10,
                    seed=11,workers=1,dm_mean=1,negative=25,compute_loss=True)
    model.build_vocab_from_freq(word_freq=freq, keep_raw_vocab=False, corpus_count=len(freq))
    before = model.wv.vectors.copy()
    model.train(documents=functions,total_examples=model.corpus_count,epochs=10,
                start_alpha=model.alpha,end_alpha=model.min_alpha)
    assert np.isfinite(model.wv.vectors).all() and np.isfinite(model.docvecs.vectors_docs).all()
    assert not np.array_equal(before,model.wv.vectors)
    assert model.docvecs.vector_size == 200
    with tempfile.TemporaryDirectory() as tmp:
        model.save(tmp+'/asm2vec')
        restored = Asm2Vec.load(tmp+'/asm2vec')
        np.testing.assert_array_equal(model.wv.vectors,restored.wv.vectors)
        np.testing.assert_array_equal(model.docvecs.vectors_docs,restored.docvecs.vectors_docs)
        inf = Asm2Vec(None,vector_size=100,window=1,min_count=1,epochs=10,seed=11,
                     workers=1,dm_mean=1,negative=25,compute_loss=True)
        inf.reset_model_for_fast_inference(restored,2)
        tokens = inf.wv.vectors.copy()
        output_weights = inf.trainables.syn1neg.copy()
        docs = inf.docvecs.vectors_docs.copy()
        inf.train(documents=functions,total_examples=restored.corpus_count,epochs=10,
                  start_alpha=inf.alpha,end_alpha=inf.min_alpha)
        np.testing.assert_array_equal(tokens,inf.wv.vectors)
        np.testing.assert_array_equal(output_weights,inf.trainables.syn1neg)
        assert not np.array_equal(docs,inf.docvecs.vectors_docs)
        assert np.isfinite(inf.docvecs.vectors_docs).all()
    return {'model':'asm2vec','gensim':gensim.__version__,'custom_algorithm':True,
            'token_update_during_train':True,'save_restore_exact':True,
            'inference_tokens_frozen':True,'inference_output_weights_frozen':True,
            'inference_documents_updated':True,'doc_dimension':200,
            'loss_limitation':'Custom Cython kernel does not expose a validated loss scalar; update/freeze behavior tested.'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=['gmn','s2v','s2v-opc','asm2vec'])
    parser.add_argument('code')
    args=parser.parse_args()
    start=time.monotonic()
    result=asm2vec_gate(args.code) if args.model=='asm2vec' else tensorflow_gate(args.model,args.code)
    result['wall_seconds']=time.monotonic()-start
    print('MODEL_GATE_RESULT '+json.dumps(result,sort_keys=True))
