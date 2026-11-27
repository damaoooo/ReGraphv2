import copy
import pytest
from rell.model_features import gmn_to_s2v


def test_opcode_adapter_preserves_all_bytes_and_keys():
    source={'a.i64':{'0x10':{'graph':'0;1::1;2::1;1::3::3',
                           'opc':'0;2::1;199::7;2::3::200'}}}
    before=copy.deepcopy(source)
    result=gmn_to_s2v(source)
    assert source==before
    assert result=={'a.i64':{'0x10':{'adj_mat':source['a.i64']['0x10']['graph'],
                                    'features_mat':source['a.i64']['0x10']['opc']}}}


def test_opcode_adapter_refuses_wrong_dimension_or_schema():
    with pytest.raises(ValueError,match='200'):
        gmn_to_s2v({'a':{'f':{'graph':'::','opc':'0::0::1::1::199'}}})
    with pytest.raises(ValueError,match='keys'):
        gmn_to_s2v({'a':{'f':{'graph':'::','opc':'::','unknown':1}}})


def test_sparse_author_vocabulary_keeps_counts_and_200_capacity(tmp_path):
    import importlib.util
    import json
    import numpy as np
    from pathlib import Path
    from rell.model_features import pad_opcode_capacity, gmn_to_s2v
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location('author_sparse_test', root/'Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py')
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    body = {'nodes':[16], 'edges':[], 'basic_blocks':{'16':{'bb_mnems':['op'+str(i) for i in range(150)]+['op0']}}}
    (tmp_path/'binary.json').write_text(json.dumps({'binary':{'arch':'x86','0x10':body}}))
    vocab = author.get_top_opcodes(str(tmp_path),200)
    assert len(vocab) == 150 and set(vocab.values()) == set(range(150))
    before = author.create_features_matrix([16],body,vocab)
    encoded = author.np_to_scipy_sparse(before)
    data = {'binary':{'0x10':{'graph':author.np_to_scipy_sparse(np.zeros((1,1))), 'opc':encoded}}}
    pad_opcode_capacity(data,len(vocab))
    after = data['binary']['0x10']['opc']
    assert after == author.np_to_scipy_sparse(np.pad(before,((0,0),(0,50))))
    assert after.rpartition('::')[0] == encoded.rpartition('::')[0]
    assert len(vocab) == 150
    assert gmn_to_s2v(data)['binary']['0x10']['features_mat'] == after
