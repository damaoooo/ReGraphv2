"""S4: embed an HF dataset subset with a trained ReLL model through the project's own export path
(evaluation.export_resumable_embeddings), Dataset-1 test settings: max_length 2048, CFG + DDG, model tokenizer.
Run with the repo (r2-train code, 422068a) on sys.path.
usage: infer_subset.py <repo_root> <dataset_dir> <model_dir> <out.npy> [batch_size]
"""
import sys
from pathlib import Path
from types import SimpleNamespace

repo, dataset, model, out = (Path(x) for x in sys.argv[1:5])
bs = int(sys.argv[5]) if len(sys.argv) > 5 else 8
sys.path.insert(0, str(repo))
import evaluation  # noqa: E402

evaluation.export_resumable_embeddings(SimpleNamespace(
    dataset=dataset, model=model, tokenizer=model / "tokenizer.json", output=out,
    batch_size=bs, max_length=2048, use_cfg=True, use_ddg=True))
print("done", out)
