# ReLL: lift, re-optimize, compare

Artifact for the paper on normalizing binary functions with LLVM IR for binary function similarity detection.

The pipeline works in three steps:

1. Lift binary functions from different architectures, compilers and optimization levels to LLVM IR, using Hex-Rays
   (or Ghidra) as the frontend.
2. Re-optimize the IR with a fixed, conservative pass sequence (`-Oc`).
3. Use the result either directly (IR-reading models) or recompiled to x86 / x86-64 objects (binary-only methods).

The layer is model-agnostic. The paper evaluates it with:

- **trained models**: ReLL, GMN, GNN-s2v, Asm2vec and HermesSim;
- **signature methods**: Catalog1 and FSS;
- **zero-shot models**: CLAP, DEJINA and Qwen3-Embedding.

All methods are scored on the same frozen candidate lists.

## Quick start

```bash
uv sync --locked                                   # Python environment (Python 3.13, Torch cu130)
uv run python -m pytest tests -q                   # unit tests + scorer smoke test (IDA tests are skipped without IDA)
sudo mkdir -p /artifact && sudo ln -s "$PWD" /artifact/rell
bash experiments/install.sh                        # link the experiment scripts into /artifact/rell/workspace
bash third_party/fetch_third_party.sh all          # baselines (Cisco Talos + our overlay), CLAP, Qwen3-Embedding
```

Lift one binary and normalize it (needs IDA Pro 9.4 with Hex-Rays and LLVM 18.1.3):

```bash
PYTHONPATH=$IDADIR/idalib/python uv run --extra pipeline python Scripts/pipeline.py --help
```

## Documentation

- `supplement/supplement.pdf` (source `supplement/supplement.tex`): the paper's supplementary material. It covers
  the `-Oc` passes, query sampling, processing time, all IR edit distances, input truncation of the embedding models,
  and a Hex-Rays simplification example.
- `AGENTS.md`: layout, environment, invariants, and which script produced which result. Start here, also when
  working with a coding agent.
- `PROVENANCE.md`: frozen files and their hashes (`lifter_id`, scorer hash), and how the released code relates to the
  code that produced the data.
- `Scripts/README.md`, `DataProcess/README.md`, `docs/TRAINING_STEPS_GUIDE.md`: pipeline, dataset and training
  details.
- `experiments/exp/lists/README.md`, `experiments/exp/s3_inline/README.md`, `experiments/exp/code/dataset1_rebuild/README.md`:
  protocol, inlining ablation and dataset rebuild procedures.

## Data

The datasets (binaries, lifted IR, features, exports), trained models and score files are distributed separately from
this repository. Place them under `/artifact/rell/workspace/data` and `/artifact/rell/workspace/exp` as described in
`AGENTS.md`.

## Licenses

`third_party/binary_function_similarity/overlay` modifies the Cisco Talos `binary_function_similarity` repository (MIT,
`third_party/binary_function_similarity/LICENSE.upstream`). CLAP, DEJINA and Qwen3-Embedding are not redistributed.
