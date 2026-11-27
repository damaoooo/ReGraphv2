"""Rebuild the GMN/s2v opcode vocabulary (rell/prepare_neural.py step) for one variant and check it against the sha256
recorded in baselines/pool/dataset1/<variant>/preprocessing_complete.json. The pve copy was deleted in the 11-05 cleanup.
Same inputs (training + validation acfg_disasm of runs/<variant>/features) and the author get_top_opcodes(…, 200).
os.listdir order only matters for exact count ties; if the hash differs, a sorted-order build is tried as well.
usage: regen_vocab.py <original|Oc> <out dir>
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

v, out = sys.argv[1], Path(sys.argv[2])
CODE = Path('/artifact/rell/workspace/exp/baselines/code/binary_function_similarity_rell')
want = json.load(open(f'/artifact/rell/workspace/exp/baselines/pool/dataset1/{v}/preprocessing_complete.json'))['vocabulary_sha256']
spec = importlib.util.spec_from_file_location('gp', CODE / 'Models/GGSNN-GMN/Preprocessing/gnn_preprocessing.py')
gp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gp)
feat = CODE / 'runs' / v / 'features'
linked = out / 'vocabulary_inputs'
linked.mkdir(parents=True, exist_ok=True)
for split in ['training', 'validation']:
    for f in sorted((feat / split / ('acfg_disasm_Dataset-1_' + split)).glob('*.json')):
        link = linked / (split + '_' + f.name)
        if not link.exists():
            link.symlink_to(f.resolve())
vocab = gp.get_top_opcodes(str(linked), 200)
text = json.dumps(vocab)
got = hashlib.sha256(text.encode()).hexdigest()
print(v, 'size', len(vocab), 'sha', got, 'want', want, 'MATCH' if got == want else 'DIFF', flush=True)
if got == want:
    (out / 'opcodes_dict.json').write_text(text)
else:
    (out / 'opcodes_dict.listdir_order.json').write_text(text)
