if __name__ != "__main__":
    import pytest
    pytest.skip("Executed inside the dedicated CPU model container", allow_module_level=True)

"""Serial wrapper versus unchanged author workers and writers, including resume."""
from collections import Counter
import importlib.util
import io
import json
from pathlib import Path
from queue import Queue
import random
import sys
import tempfile

sys.path.insert(0,'/repo/Models/Asm2vec')
import i2v_preprocessing as author
from i2v_preprocessing_serial import preprocess

with tempfile.TemporaryDirectory() as temp:
    base=Path(temp)
    inputs=base/'input';inputs.mkdir()
    # Two distinct binaries, deterministic order independent of creation order.
    source=Path('/repo/IDA_scripts/IDA_acfg_disasm/testdata/hello_acfg_disasm.json')
    raw=json.loads(source.read_text())
    original=next(iter(raw.values()))
    for name in ['b','a']:
        (inputs/(name+'.json')).write_text(json.dumps({name:original}))
    summary=preprocess(inputs,base/'out')
    random.seed(11)
    counter=Counter();walks=[]
    for path in sorted(inputs.glob('*.json')):
        cq,fq=Queue(),Queue()
        author.worker_func(cq,fq,str(path),summary['config'])
        counter+=cq.get();walks.append(fq.get())
    selected,dropped,counts=author.select_tokens(counter,3,None)
    out=io.StringIO();out.write('func_id,random_walk\n')
    id2func,func2id={},{}
    for data in walks:
        author.save_rwalks_to_file_inner(True,50000,data,id2func,func2id,out,selected,len(id2func))
    assert (base/'out/random_walks_a2v.csv').read_text()==out.getvalue()
    assert json.loads((base/'out/counter_dict.json').read_text())==counts
    assert json.loads((base/'out/id2func.json').read_text())=={str(k):v for k,v in id2func.items()}
    # Replay consumes the cached RNG continuation and must not regenerate walks.
    before={p.name:p.read_bytes() for p in (base/'out').glob('*.csv')}
    preprocess(inputs,base/'out')
    assert before=={p.name:p.read_bytes() for p in (base/'out').glob('*.csv')}
    preprocess(inputs,base/'second')
    assert before=={p.name:p.read_bytes() for p in (base/'second').glob('*.csv')}
    print('MODEL_GATE_RESULT '+json.dumps({'model':'asm2vec','serial_reference_exact':True,
         'cache_resume_exact':True,'fresh_repeat_exact':True,'functions':summary['functions']}))
