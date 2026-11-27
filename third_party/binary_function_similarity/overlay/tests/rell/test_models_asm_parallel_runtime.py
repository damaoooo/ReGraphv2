"""Real process parallelism, serial author equality, partial cache migration."""
if __name__ not in ('__main__', '__mp_main__'):
    import pytest
    pytest.skip('Dedicated custom Cisco Gensim container', allow_module_level=True)

from collections import Counter
import io
import json
import os
from pathlib import Path
from queue import Queue
import random
import shutil
import sys
import tempfile
sys.path.insert(0,'/repo/Models/Asm2vec')
import i2v_preprocessing as author
from i2v_preprocessing_serial import preprocess


def outputs(path):
    return {name:(path/name).read_bytes() for name in
            ['random_walks_a2v.csv','counter_dict.json','id2func.json',
             'vocabulary.csv','vocabulary_dropped.csv']}


def main():
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp); inputs=base/'inputs';inputs.mkdir()
        if '--input' in sys.argv:
            source=Path(sys.argv[sys.argv.index('--input')+1])
            paths=sorted(source.glob('*.json'),key=lambda p:p.stat().st_size)[:8]
            assert len(paths)==8
            for path in paths:
                shutil.copyfile(path,inputs/path.name)
        else:
            raw=json.loads(Path('/repo/IDA_scripts/IDA_acfg_disasm/testdata/hello_acfg_disasm.json').read_text())
            original=next(iter(raw.values()))
            for i in range(8):
                (inputs/('%02d.json'%i)).write_text(json.dumps({'bin%d'%i:original}))
        serial=preprocess(inputs,base/'serial',workers=1)
        parallel=preprocess(inputs,base/'parallel',workers=3)
        assert len(parallel['worker_pids'])>=2,parallel
        assert os.getpid() not in parallel['worker_pids']
        assert outputs(base/'serial')==outputs(base/'parallel')
        assert serial['input_keys']==parallel['input_keys']
        random.seed(11);counter=Counter();walks=[]
        for path in sorted(inputs.glob('*.json')):
            cq,fq=Queue(),Queue()
            author.worker_func(cq,fq,str(path),serial['config'])
            counter+=cq.get();walks.append(fq.get())
        selected,_,counts=author.select_tokens(counter,3,None)
        out=io.StringIO();out.write('func_id,random_walk\n');ids={};reverse={}
        for data in walks:
            author.save_rwalks_to_file_inner(True,50000,data,ids,reverse,out,selected,len(ids))
        assert (base/'parallel/random_walks_a2v.csv').read_text()==out.getvalue()
        # Keep only a prefix of old-format serial caches, then resume in parallel.
        for key in serial['input_keys'][3:]:
            (base/'serial/walk_cache'/(key+'.pkl')).unlink()
        before={p.name:p.stat().st_mtime_ns for p in (base/'serial/walk_cache').glob('*.pkl')}
        preprocess(inputs,base/'serial',workers=3)
        assert outputs(base/'serial')==outputs(base/'parallel')
        assert all((base/'serial/walk_cache'/name).stat().st_mtime_ns==mtime for name,mtime in before.items())
        print('MODEL_GATE_RESULT '+json.dumps(dict(model='asm2vec',author_exact=True,
              workers_1_3_exact=True,partial_cache_migration_exact=True,
              real_worker_pids=parallel['worker_pids'],functions=serial['functions'])),flush=True)


if __name__=='__main__':
    main()
