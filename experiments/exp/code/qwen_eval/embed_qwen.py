"""Qwen3-Embedding embeddings for a paired Qwen text pool (in-process transformers; no TEI round trip).

Official Qwen3-Embedding usage: left padding, the tokenizer appends <|endoftext|> (also after truncation), last-token
pooling, L2 normalization, query format 'Instruct: <task>\nQuery:<text>'. The task is symmetric (function vs function),
so every function gets the same instruction; asm and oc_ir differ only in the code-type noun.
Batches are built over length-sorted texts with dynamic padding; --adapter merges a lora.py adapter into --model.
Probe: --probe functions are re-embedded one at a time without padding and compared with the batched result.
usage: embed_qwen.py <pool dir> <kind asm|oc_ir> <out dir> [--model Qwen/Qwen3-Embedding-0.6B] [--adapter DIR]
                     [--max-length 2048] [--full-size N]   (N: also write full_embeddings.npy indexed by full_pool_index)
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer

TASK = {'asm': 'Given the assembly code of a binary function, retrieve the same source function compiled for a different architecture, compiler, compiler version or optimization level',
        'oc_ir': 'Given the lifted and normalized LLVM IR of a binary function, retrieve the same source function compiled for a different architecture, compiler, compiler version or optimization level'}
TASK['o0_ir'] = TASK['oc_ir']  # O0 IR is lifted and normalized too; same instruction so only the input differs
TASK['pseudo'] = TASK['asm'].replace('the assembly code', 'the decompiled C pseudo-code')
TASK['pseudo_anon'] = TASK['pseudo']  # names and strings anonymized like the IR; same instruction
TASK['asm_norm'] = TASK['asm']  # Talos-normalized asm (no absolute addresses); same instruction
TASK['oc_ir_canon'] = TASK['oc_ir']  # Oc IR with local names renumbered in order of appearance; same instruction
TASK['o0_ir_canon'] = TASK['oc_ir']  # O0 IR (lifted, no LLVM re-opt) with local names renumbered; same instruction
for _k in ('oc_re_asm_norm', 'o0_re_asm_norm', 'o3_re_asm_norm', 'mg_re_asm_norm'):
    TASK[_k] = TASK['asm']  # 2026-11-10: asm of the .re builds; same instruction as asm_norm
for _k in ('oc_ir', 'asm', 'asm_norm', 'oc_ir_canon', 'o0_ir_canon'):
    TASK['cu_' + _k] = TASK[_k]  # coreutils cross-dataset pools; same instructions


def instruct(kind, text):
    return f'Instruct: {TASK[kind]}\nQuery:{text}'


def load(model_name, adapter, attn='flash_attention_2'):
    tok = AutoTokenizer.from_pretrained(model_name, padding_side='left')
    model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation=attn).cuda().eval()
    if adapter:
        import lora
        lora.merge(model, adapter)
    return tok, model


@torch.no_grad()
def encode(tok, model, texts, max_length):
    batch = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt').to('cuda')
    hidden = model(**batch).last_hidden_state
    assert bool((batch['attention_mask'][:, -1] == 1).all())  # left padding: last position is the real last token
    return F.normalize(hidden[:, -1].float(), p=2, dim=1), batch['attention_mask'].sum(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pool', type=Path)
    p.add_argument('kind', choices=list(TASK))
    p.add_argument('out', type=Path)
    p.add_argument('--model', default='Qwen/Qwen3-Embedding-0.6B')
    p.add_argument('--adapter')
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--token-budget', type=int, default=65536, help='max padded tokens per batch')
    p.add_argument('--full-size', type=int)
    p.add_argument('--probe', type=int, default=256)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--positions', help='a:b, embed only positions a..b of the shard\'s longest-first order (rebalancing); '
                                       'progress is checkpointed to <out>/progress.npz and resumed on restart')
    p.add_argument('--merge', nargs='+', type=Path, help='shard output dirs to merge into <out> (no GPU work)')
    p.add_argument('--attn', default='flash_attention_2', help='flash_attention_2 or sdpa (e.g. where flash-attn is unavailable)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ds = load_from_disk(str(a.pool))
    if a.merge:
        return merge(a, ds)
    rows = np.arange(len(ds))[a.shard::a.shards]
    texts = [instruct(a.kind, t) for t in ds.select(rows)['text']]
    order = np.argsort([-len(t) for t in texts], kind='stable')  # longest first: OOM shows up immediately
    if a.positions:
        lo, hi = (int(x) if x else None for x in a.positions.split(':'))
        keep = order[lo:hi]
        rows, texts = rows[keep], [texts[j] for j in keep]
        order = np.arange(len(keep))  # already longest-first
    tok, model = load(a.model, a.adapter, a.attn)
    emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    ntok = np.zeros(len(texts), dtype=np.int32)
    start, i, report = time.monotonic(), 0, 0
    ckpt, last_ckpt = a.out / 'progress.npz', time.monotonic()
    if a.positions and ckpt.exists():
        c = np.load(ckpt)
        assert c['positions'].item() == a.positions and (c['rows'] == rows).all()
        i = int(c['done'])
        emb[:i], ntok[:i] = c['emb'][:i], c['ntok'][:i]
        print(json.dumps({'resumed_at': i}), flush=True)
        report = i
    est_chars_per_token = 2.0  # conservative (code tokenizes at roughly 2.5-4 chars per token) so batches stay under budget
    while i < len(order):
        longest = min(a.max_length, int(len(texts[order[i]]) / est_chars_per_token) + 64)
        size = max(1, min(256, a.token_budget // max(longest, 1)))
        idx = order[i:i + size]
        e, n = encode(tok, model, [texts[j] for j in idx], a.max_length)
        emb[idx] = e.cpu().numpy()
        ntok[idx] = n.cpu().numpy()
        i += len(idx)
        if i >= report:
            print(json.dumps({'done': i, 'total': len(texts), 'seconds': round(time.monotonic() - start, 1)}), flush=True)
            report += 20000
        if a.positions and time.monotonic() - last_ckpt > 600:
            np.savez(a.out / 'progress.tmp.npz', positions=a.positions, rows=rows, done=i, emb=emb[:i], ntok=ntok[:i])
            (a.out / 'progress.tmp.npz').replace(ckpt)
            last_ckpt = time.monotonic()
    assert np.isfinite(emb).all() and (np.abs(np.linalg.norm(emb, axis=1) - 1) < 1e-3).all()
    rng = np.random.default_rng(7)
    probe_idx = rng.choice(len(texts), size=min(a.probe, len(texts)), replace=False)
    single = np.stack([encode(tok, model, [texts[j]], a.max_length)[0][0].cpu().numpy() for j in probe_idx])
    cos = (single * emb[probe_idx]).sum(1)
    np.save(a.out / 'embeddings.npy', emb)
    np.save(a.out / 'rows.npy', rows)
    meta = {'pool': str(a.pool), 'kind': a.kind, 'model': a.model, 'adapter': a.adapter, 'max_length': a.max_length,
            'shard': a.shard, 'shards': a.shards, 'positions': a.positions,
            'rows': len(texts), 'dim': int(emb.shape[1]), 'seconds': round(time.monotonic() - start, 1),
            'instruction': TASK[a.kind], 'truncated_share': float((ntok >= a.max_length).mean()),
            'median_tokens': float(np.median(ntok)), 'probe_unpadded_vs_batched_min_cos': float(cos.min()),
            'probe_mean_cos': float(cos.mean()), 'torch': torch.__version__,
            'embeddings_sha256': hashlib.sha256((a.out / 'embeddings.npy').read_bytes()).hexdigest()}
    if a.full_size and a.shards == 1:
        write_full(a.out, emb, np.asarray(ds['full_pool_index']), a.full_size)
        meta['full_size'] = a.full_size
    np.save(a.out / 'n_tokens.npy', ntok)
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


def write_full(out, emb, full_index, size):
    full = np.lib.format.open_memmap(out / 'full_embeddings.npy', mode='w+', dtype=np.float32, shape=(size, emb.shape[1]))
    full[full_index] = emb
    full.flush()


def merge(a, ds):
    metas = [json.loads((d / 'meta.json').read_text()) for d in a.merge]
    assert all(m['kind'] == a.kind and m['model'] == metas[0]['model'] and m['adapter'] == metas[0]['adapter'] for m in metas)
    all_rows = np.concatenate([np.load(d / 'rows.npy') for d in a.merge])
    assert len(all_rows) == len(ds) and (np.sort(all_rows) == np.arange(len(ds))).all()  # every row exactly once
    emb, ntok = None, np.zeros(len(ds), dtype=np.int32)
    for d in a.merge:
        r, e = np.load(d / 'rows.npy'), np.load(d / 'embeddings.npy')
        if emb is None:
            emb = np.zeros((len(ds), e.shape[1]), dtype=np.float32)
        emb[r] = e
        ntok[r] = np.load(d / 'n_tokens.npy')
    assert (np.abs(np.linalg.norm(emb, axis=1) - 1) < 1e-3).all()
    np.save(a.out / 'embeddings.npy', emb)
    np.save(a.out / 'n_tokens.npy', ntok)
    meta = dict(metas[0], shard=None, rows=len(ds), merged_from=[str(d) for d in a.merge],
                seconds=max(m['seconds'] for m in metas), truncated_share=float((ntok >= metas[0]['max_length']).mean()),
                median_tokens=float(np.median(ntok)), probe_unpadded_vs_batched_min_cos=min(m['probe_unpadded_vs_batched_min_cos'] for m in metas),
                embeddings_sha256=hashlib.sha256((a.out / 'embeddings.npy').read_bytes()).hexdigest())
    if a.full_size:
        write_full(a.out, emb, np.asarray(ds['full_pool_index']), a.full_size)
        meta['full_size'] = a.full_size
    (a.out / 'meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
