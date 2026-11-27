"""S12: rebuild an Asm2vec walk vocabulary (asm_walks_training/vocabulary.csv, deleted with pve /data/rell-baselines) from a
trained model: the tokens of model.wv minus 'UNK'. Training ran with min_count=1 on walks whose out-of-vocabulary tokens
were already 'UNK', so wv holds exactly the selected tokens that occur in the training walks (+ UNK).
--check M V: compare a model's wv with an existing vocabulary.csv (validation on the R1 'fresh' run).
Runs inside rell-asm2vec:cpu (author gensim).
usage: asm2vec_vocab.py MODEL_DIR OUT.csv | asm2vec_vocab.py --check MODEL_DIR VOCAB.csv
"""
import sys

from gensim.models.callbacks import CallbackAny2Vec
from gensim.models.doc2vec import Doc2Vec


class GensimLogCallback(CallbackAny2Vec):  # pickled with the model by i2v.py; only needs to unpickle
    pass


def tokens(model_dir):
    m = Doc2Vec.load(model_dir + '/asm2vec_checkpoint')
    wv = m.wv
    keys = list(wv.index2word) if hasattr(wv, 'index2word') else list(wv.index_to_key)
    return keys


if sys.argv[1] == '--check':
    keys = set(tokens(sys.argv[2]))
    voc = set(open(sys.argv[3]).read().splitlines())
    print('model', len(keys), 'vocab', len(voc), 'model-vocab', sorted(keys - voc)[:10], len(keys - voc),
          'vocab-model', sorted(voc - keys)[:10], len(voc - keys))
else:
    keys = tokens(sys.argv[1])  # R1 check: wv keys == vocabulary.csv as sets (UNK included if the file has it)
    with open(sys.argv[2], 'w') as f:
        f.write('\n'.join(keys) + '\n')
    print('tokens', len(keys))
