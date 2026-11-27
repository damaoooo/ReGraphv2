"""Execute inside rell-asm2vec:cpu; optional --scale exercises 8,493,760 walks."""
if __name__ != '__main__':
    import pytest
    pytest.skip('Dedicated custom Cisco Gensim container', allow_module_level=True)

from collections import Counter
import json
import logging
from pathlib import Path
import resource
import sys
import tempfile
import numpy as np

sys.path.insert(0, '/repo/Models/Asm2vec')
import i2v


def main():
    i2v.log = logging.getLogger('asm-stream-test')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'walks.csv'
        row = 'mov::eax::ebx;add::eax::1;ret'
        with path.open('w') as f:
            f.write('func_id,random_walk\n')
            for n in range(4000):
                f.write('%d,%s\n' % (n % 4, row))
            # Match pandas dropna, including literal default NA values.
            f.write('2,\n3,NA\n')
        eager = i2v.create_gensim_functions_list(i2v.read_rand_walks_csv(path))
        stream = i2v.Asm2VecCorpus(path, chunksize=7)
        assert list(stream) == eager == list(stream)
        counts = Counter(row.replace('::',';').split(';'))
        counts = {k:v*4000 for k,v in counts.items()}
        config = dict(vector_size=8, window=1, min_count=1, epochs=3,
                      seed=11, workers=1, dm_mean=1, negative=2,
                      model_name='asm2vec')
        ids = {str(i):i for i in range(4)}
        a = i2v.run_gensim_training_asm2vec(eager, config, ids, counts)
        b = i2v.run_gensim_training_asm2vec(stream, config, ids, counts)
        for left,right in [(a.wv.vectors,b.wv.vectors),
                           (a.trainables.syn1neg,b.trainables.syn1neg),
                           (a.docvecs.vectors_docs,b.docvecs.vectors_docs)]:
            np.testing.assert_array_equal(left,right)
        assert a.corpus_count == b.corpus_count == len(counts)
        ia = i2v.run_gensim_inference_asm2vec(eager,config,ids,a)
        ib = i2v.run_gensim_inference_asm2vec(stream,config,ids,b)
        np.testing.assert_array_equal(ia.docvecs.vectors_docs,ib.docvecs.vectors_docs)
        np.testing.assert_array_equal(ia.wv.vectors,ib.wv.vectors)
        result = dict(model='asm2vec', custom_gensim=True, walks=len(eager),
                      epochs=3, training_exact=True,inference_exact=True,
                      corpus_count=len(counts),corpus_count_semantics='upstream vocabulary cardinality')
        if '--scale' in sys.argv:
            total=8493760
            with path.open('w') as f:
                f.write('func_id,random_walk\n')
                block='0,'+row+'\n'
                for start in range(0,total,10000):
                    f.write(block*min(10000,total-start))
            baseline=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            n=0
            for item in i2v.Asm2VecCorpus(path):
                n+=1
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            assert n==total
            assert peak-baseline < 64*1024,(baseline,peak)
            result.update(scale_walks=n,peak_rss_kib=peak,rss_growth_kib=peak-baseline)
        print('MODEL_GATE_RESULT '+json.dumps(result),flush=True)


if __name__=='__main__':
    main()
