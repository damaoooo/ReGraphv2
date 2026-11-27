if __name__ != "__main__":
    import pytest
    pytest.skip("Executed inside the dedicated CPU model container", allow_module_level=True)

"""Author preprocessing golden fixtures and opcode schema/decoder equality."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from click.testing import CliRunner

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

root=Path('/repo')
kind=sys.argv[1]
if kind=='gmn':
    base=root/'Models/GGSNN-GMN/Preprocessing'
    module=load('prep',str(base/'gnn_preprocessing.py'))
    with tempfile.TemporaryDirectory() as tmp:
        result=CliRunner().invoke(module.main,['-i',str(base/'testdata/acfg_disasm'),
                 '-d',str(base/'testdata/opcodes_dict.json'),'-o',tmp])
        assert result.exit_code==0, result.output
        actual=json.loads((Path(tmp)/'graph_func_dict_opc_200.json').read_text())
        reference=json.loads((base/'testdata/gnn_gt.json').read_text())
        assert actual==reference
        sys.path.insert(0,str(root))
        from rell.model_features import gmn_to_s2v
        converted=gmn_to_s2v(actual)
        sys.path.insert(0,str(root/'Models/GNN-s2v/NeuralNetwork'))
        from core.pair_factory_utils import str_to_scipy_sparse
        for idb,functions in actual.items():
            for addr,features in functions.items():
                np.testing.assert_array_equal(str_to_scipy_sparse(features['graph']),
                       str_to_scipy_sparse(converted[idb][addr]['adj_mat']))
                np.testing.assert_array_equal(str_to_scipy_sparse(features['opc']),
                       str_to_scipy_sparse(converted[idb][addr]['features_mat']))
        print('MODEL_GATE_RESULT '+json.dumps({'model':'gmn+s2v-opc','golden_preprocessing':True,
                  'schema_decoder_exact':True,'functions':sum(map(len,actual.values()))}))
elif kind=='s2v':
    base=root/'Models/GNN-s2v/Preprocessing'
    module=load('prep',str(base/'digraph_numerical_features.py'))
    with tempfile.TemporaryDirectory() as tmp:
        result=CliRunner().invoke(module.main,['-i',str(base/'testdata/acfg_features'),'-o',tmp])
        assert result.exit_code==0, result.output
        actual=json.loads((Path(tmp)/'digraph_numerical_features.json').read_text())
        reference=json.loads((base/'testdata/digraph_numerical_features_gt.json').read_text())
        assert actual==reference
        print('MODEL_GATE_RESULT '+json.dumps({'model':'s2v-manual','golden_preprocessing':True,
                  'functions':sum(map(len,actual.values()))}))
else:
    raise ValueError(kind)
