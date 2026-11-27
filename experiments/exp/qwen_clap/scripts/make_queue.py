"""Write qwen_clap/queue.txt: Dataset-1 units, 0.6B first (4 strided shards per kind), then 4B (12 per kind)."""
from pathlib import Path

lines = [f'dataset1 {k} 06b {s} 4' for k in ('oc_ir_canon', 'asm_norm') for s in range(4)]
lines += [f'dataset1 {k} 4b {s} 12' for k in ('oc_ir_canon', 'asm_norm') for s in range(12)]
Path('/artifact/rell/workspace/exp/qwen_clap/queue.txt').write_text('\n'.join(lines) + '\n')
print(len(lines))
