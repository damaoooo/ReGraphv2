"""Zero-shot embeddings with other code-embedding families, re-using embed_qwen.py's batching, sharding, probe and merge.
Family (env EMB_FAMILY) selects the official usage from each model card. The task is symmetric and the scorer takes one
matrix, so every function gets the same (query-side) prompt.
  jina: left padding, last-token pooling, official code2code query prompt
  codex2b: right padding, last non-pad token pooling, 'Instruct: <official example>\nQuery: <text>'
  codex400m: right padding, CLS pooling, no prompt (the card's example uses none)
"""
import os
import embed_qwen as E
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

FAM = os.environ['EMB_FAMILY']
PROMPT = {'jina': 'Find an equivalent code snippet given the following code snippet:\n',
          'codex2b': 'Instruct: Given Code or Text, retrieval relevant content\nQuery: ',
          'codex400m': ''}[FAM]
for k in list(E.TASK):
    E.TASK[k] = PROMPT
E.instruct = lambda kind, text: PROMPT + text


def load(name, adapter, attn='flash_attention_2'):
    assert adapter is None
    if FAM == 'jina':
        tok = AutoTokenizer.from_pretrained(name, padding_side='left')
        m = AutoModel.from_pretrained(name, dtype=torch.bfloat16, attn_implementation=attn).cuda().eval()
    elif FAM == 'codex400m':
        tok = AutoTokenizer.from_pretrained(name, padding_side='right')
        m = AutoModel.from_pretrained(name, dtype=torch.bfloat16, trust_remote_code=True).cuda().eval()
    else:
        # The card's wrapper class calls from_pretrained inside its __init__, which fails on current transformers (meta
        # tensors), so load the inner Gemma2Model from the same remote-code file directly; wrapper pooling is replicated.
        # sdpa is what reproduces the card's example scores (float32: 69.2693/58.4161, card 69.2693/58.4161); eager does not.
        cls = get_class_from_dynamic_module('modeling_gemma2.Gemma2Model', name)
        m, info = cls.from_pretrained(name, is_causal=False, dtype=torch.bfloat16, attn_implementation='sdpa', output_loading_info=True)
        assert not info['missing_keys'] and not info['unexpected_keys'], info
        m = m.cuda().eval()
        tok = AutoTokenizer.from_pretrained(name, padding_side='right')
        if not tok.pad_token:
            tok.pad_token = tok.eos_token
    return tok, m


@torch.no_grad()
def encode(tok, model, texts, max_length):
    b = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors='pt').to('cuda')
    n = b['attention_mask'].sum(1)
    if FAM == 'jina':
        h = model(**b).last_hidden_state
        assert bool((b['attention_mask'][:, -1] == 1).all())
        v = h[:, -1]
    elif FAM == 'codex400m':
        v = model(**b).last_hidden_state[:, 0]
    else:
        h = model(**b).last_hidden_state
        v = h[torch.arange(len(h), device=h.device), n - 1]
    return F.normalize(v.float(), p=2, dim=1), n


E.load, E.encode = load, encode
if __name__ == '__main__':
    E.main()
