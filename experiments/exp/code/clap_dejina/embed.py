"""Zero-shot embeddings for CLAP (hustcw/clap-asm on CLAP-format assembly) and DEJINA (its released jina checkpoint on
Hex-Rays pseudo-code), from extract.py outputs. No training on Dataset-1.

CLAP:   AsmTokenizer(list of {"1": insn, ...}) -> AsmEncoder, as CLAP's clap_evaluation.py (bf16 autocast);
        the tokenizer truncates at model_max_length 1024.
DEJINA: the checkpoint is a sentence-transformers model (JinaBERT + mean pooling, max_seq_length 1024); loaded
        with AutoModel (trust_remote_code) and mean-pooled over the attention mask, as its 1_Pooling config says.
Both are L2-normalized (cosine). Rows are full_pool_index values; failed exports get no row.
  embed  <kind clap|dejina> <export dir> <out dir> [--shard k --shards n]
  merge  <out dir> <shard dirs...> [--full-size 1345160]   -> full_embeddings.npy (zero rows where missing)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

CLAP_MODEL = '/home/user/.cache/huggingface/hub/models--hustcw--clap-asm/snapshots/620f4beba2edce172e8f35e263399716494950c9'
DEJINA_MODEL = str(Path(__file__).resolve().parent / 'src/DEJINA/checkpoint')
FULL = 1345160


def load_records(export_dir, field, shard, shards):
    recs = []
    for f in sorted(Path(export_dir).glob('*.jsonl')):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if field in r and r[field]:
                recs.append((r['i'], r[field]))
    recs.sort(key=lambda x: x[0])
    return recs[shard::shards]


def embed(a):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    field = 'asm' if a.kind == 'clap' else 'code'
    recs = load_records(a.export, field, a.shard, a.shards)
    path = CLAP_MODEL if a.kind == 'clap' else DEJINA_MODEL
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModel.from_pretrained(path, trust_remote_code=True).cuda().eval()
    size = lambda x: sum(len(v) for v in x.values()) if isinstance(x, dict) else len(x)
    order = sorted(range(len(recs)), key=lambda k: -size(recs[k][1]))  # longest first, dynamic padding
    out = np.zeros((len(recs), 768), dtype=np.float32)
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for b in range(0, len(order), a.batch):
            idx = order[b:b + a.batch]
            items = [recs[k][1] for k in idx]
            if a.kind == 'clap':
                inputs = tok(items, padding=True, pad_to_multiple_of=8, return_tensors='pt').to('cuda')
                e = model(**inputs)
                e = e if torch.is_tensor(e) else e[0]
            else:
                inputs = tok(items, padding=True, truncation=True, max_length=1024, return_tensors='pt').to('cuda')
                h = model(**inputs)[0]
                m = inputs['attention_mask'].unsqueeze(-1).to(h.dtype)
                e = (h * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = F.normalize(e.float(), dim=1).cpu().numpy()
            if (b // a.batch) % 200 == 0:
                print(json.dumps({'done': b + len(idx), 'total': len(recs), 's': round(time.monotonic() - start)}), flush=True)
    assert np.isfinite(out).all()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.save(Path(a.out) / 'embeddings.npy', out)
    np.save(Path(a.out) / 'rows.npy', np.array([r[0] for r in recs], dtype=np.int64))
    meta = {'kind': a.kind, 'model': path, 'export': str(a.export), 'shard': a.shard, 'shards': a.shards,
            'rows': len(recs), 'seconds': round(time.monotonic() - start), 'torch': torch.__version__}
    (Path(a.out) / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def merge(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    full = np.lib.format.open_memmap(Path(a.out) / 'full_embeddings.npy', mode='w+', dtype=np.float32, shape=(a.full_size, 768))
    n, seen = 0, set()
    for d in a.dirs:
        r, e = np.load(Path(d) / 'rows.npy'), np.load(Path(d) / 'embeddings.npy')
        assert not seen & set(r.tolist())
        seen |= set(r.tolist())
        full[r] = e
        n += len(r)
    full.flush()
    (Path(a.out) / 'merge.json').write_text(json.dumps({'rows': n, 'from': [str(d) for d in a.dirs]}, indent=2) + '\n')
    print('merged rows', n, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed')
    e.add_argument('kind', choices=['clap', 'dejina'])
    e.add_argument('export')
    e.add_argument('out')
    e.add_argument('--shard', type=int, default=0)
    e.add_argument('--shards', type=int, default=1)
    e.add_argument('--batch', type=int, default=64)
    m = sub.add_parser('merge')
    m.add_argument('out')
    m.add_argument('dirs', nargs='+')
    m.add_argument('--full-size', type=int, default=FULL)
    a = p.parse_args()
    embed(a) if a.cmd == 'embed' else merge(a)
