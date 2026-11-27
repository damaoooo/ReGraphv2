"""Minimal LoRA (no peft dependency; the project .venv is not modified).

W x + (alpha / r) * B A dropout(x) on the selected nn.Linear layers; base weights frozen, A kaiming-uniform, B zero.
Adapters are saved as lora.pt (A/B tensors) + lora.json (config); merge() folds them into the base weights.
"""
import json
import math
from pathlib import Path

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.T @ self.lora_B.T) * self.scale


def apply(model: nn.Module, targets=('q_proj', 'k_proj', 'v_proj', 'o_proj'), r=16, alpha=32, dropout=0.05):
    for p in model.parameters():
        p.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split('.')[-1] in targets]
    for n in names:
        parent = model.get_submodule(n.rsplit('.', 1)[0])
        setattr(parent, n.rsplit('.', 1)[1], LoRALinear(getattr(parent, n.rsplit('.', 1)[1]), r, alpha, dropout))
    model._lora_config = {'targets': list(targets), 'r': r, 'alpha': alpha, 'dropout': dropout, 'layers': len(names)}
    return model


def save(model: nn.Module, path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if 'lora_' in n}, path / 'lora.pt')
    (path / 'lora.json').write_text(json.dumps(model._lora_config, indent=2))


@torch.no_grad()
def merge(model: nn.Module, path):
    """Load an adapter saved by save() into a fresh base model and fold it into the weights (inference)."""
    path = Path(path)
    cfg = json.loads((path / 'lora.json').read_text())
    state = torch.load(path / 'lora.pt', map_location='cpu')
    scale, done = cfg['alpha'] / cfg['r'], 0
    for n, m in list(model.named_modules()):
        if isinstance(m, nn.Linear) and n.split('.')[-1] in cfg['targets']:
            A, B = state[n + '.lora_A'], state[n + '.lora_B']
            m.weight += (B.float() @ A.float() * scale).to(m.weight.dtype).to(m.weight.device)
            done += 1
    assert done == cfg['layers'] == len(state) // 2, (done, cfg['layers'], len(state))
    return model
