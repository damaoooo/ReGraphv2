# Agent guide: ReLL artifact

This repository is the artifact of the paper "lift binaries to LLVM IR, re-optimize the IR with a fixed pass sequence
(`-Oc`), and use the normalized IR as the input of binary function similarity detection (BFSD)". It contains:

- the lifter and normalization pipeline;
- the ReLL model;
- the evaluation protocol shared by every method;
- the scripts that ran each experiment.

The paper's claim is about the value of the normalization layer itself, not that ReLL is the best model.

Read this file, then `README.md`, `PROVENANCE.md` and `Scripts/README.md`. Do not invent or estimate result numbers:
every number comes from a score file produced by `Scripts/scoring/score_candidates.py`.

## Layout

| Path | Content |
|---|---|
| `Scripts/ida2llvm.py` | Hex-Rays microcode -> LLVM IR lifter (IDA 9.4 idalib). Frozen; see `PROVENANCE.md` |
| `Scripts/ghidra2llvm.py`, `ghidra2llvm_raw.py` | Ghidra P-Code -> LLVM IR lifter (frontend ablation). Frozen |
| `Scripts/ida2llvm_generated.py` | earliest-microcode ("MG") lifter (ablation). Frozen |
| `Scripts/pipeline.py`, `task1_lift.py` .. `task4_recompile.py` | lift -> re-optimize (O0/O1/O2/O3/Os/Oz/Oc) -> extract functions -> recompile to x86 / x86-64 objects (`.re`) |
| `Scripts/cluster/` | sharded Slurm drivers used to generate the datasets (IDA stage, opt stage, `.re` packing, ReLL text sets, IR similarity, EIR ablation) |
| `Scripts/scoring/` | candidate-list sampler (PCG64, seed 42), list tests, and the frozen scorer |
| `Scripts/train/` | ReLL training and evaluation entry points |
| `DataProcess/`, `GraphBuilder/`, `Tokenizer/`, `Model/`, `Pretrain/`, `evaluation.py`, `inference.py` | dataset building (tokens, CFG, DDG), ModernBERT + graph encoder, MoCo training, embedding |
| `LLVMTools/` | C++ LLVM passes: CFG / DDG exporters, metadata remover, function splitter (CMake) |
| `experiments/exp/` | scripts of the main experiments, in the layout of the original workspace (see below) |
| `experiments/exp_inline/` | scripts of the inlining ablation |
| `third_party/` | fetch script for the baselines and models; our overlay on the Cisco Talos baseline repository |
| `tests/` | unit tests (IDA modules are stubbed); `test_scorer_smoke.py` runs the scorer on synthetic lists |

## Fixed paths

The experiment scripts hard-code one layout. They were written for a single workstation plus GPU hosts and a Slurm
cluster, and the paths were anonymized to `/artifact/rell`:

```bash
sudo mkdir -p /artifact && sudo ln -s "$PWD" /artifact/rell   # if the checkout is elsewhere
bash experiments/install.sh                                     # links experiments/* into /artifact/rell/workspace/{exp,exp_inline}
```

- `workspace/data/` holds the delivered datasets: binaries, lifted and re-optimized IR, IDA feature packs, CLAP and
  DEJINA exports, IR-distance pairs and Ghidra lifts. Each delivered directory carries a `NOTES.txt` with the exact
  lifter version, the lift settings and the counts.
- `workspace/exp/` holds pools, candidate lists, embeddings and scores. Code and outputs share directories (for
  example, `exp/dejina/run_dejina.sh` writes `exp/dejina/emb/`), which is why the code is linked in and not run from
  `experiments/`.
- `workspace/` is git-ignored. Never commit data, embeddings or scores.

Other fixed paths are listed below. `third_party/fetch_third_party.sh` creates the links marked "linked"; set up the
rest yourself, or edit the variable at the top of the script that uses it.

| Path in the scripts | What must be there |
|---|---|
| `workspace/exp/baselines/code/binary_function_similarity_rell`, `/artifact/rell/baseline/binary_function_similarity_rell` | the baseline repository with our overlay (linked). Its `.venv` and `compiler_subset/.venv` come from `uv sync` in those directories |
| `experiments/exp/code/clap_dejina/src/{CLAP,DEJINA}` | CLAP code and the DEJINA checkpoint (linked) |
| `/home/user/.cache/huggingface/hub/...` | HuggingFace cache with clap-asm and Qwen3-Embedding at the pinned revisions. Use the same `$HOME`, or link it |
| `/home/user/ida-pro-9.4` | IDA Pro 9.4 install (`IDADIR`) |
| `/home/user/tools/revng` | rev.ng (EIR ablation only) |
| `/home/user/miniconda3/envs/hermessim`, `/home/user/HermesSim-coreutils` | HermesSim environment and its `gsat` jar (from the HermesSim release) |
| `/home/user/coreutils-irsim/code`, `/home/user/HermesSim-from-cluster-irsim/code` | the IR-text helper, i.e. `Scripts/cluster/irsim/irsim_text.py` (only `canon()` is used there) |
| `/scratch/user/...`, `~/r2qwen`, `~/r2eval*`, `~/r2dejina` | cluster and remote work directories; the scripts create them |

Some orchestration scripts copy work to remote GPU or CPU hosts over ssh. The host names (`gpu1`, `gpu2`, `pve1`,
`pve2`) and addresses (`10.0.0.x`) are placeholders. Run the same steps locally, or replace the host names; the
container calls inside are what matters.

## Environment

- **Python.** Install with `uv sync --locked`. Add `--extra pipeline` for data generation and `--extra fa2` for
  FlashAttention (needs a CUDA 13 toolkit; see `docs/TRAINING_STEPS_GUIDE.md`). Python 3.13, Torch 2.10 cu130.
- **LLVM 18.1.3**: `opt`, `clang`, `llvm-as`, `llvm-extract`, `llvm-dis`. `.re` files and IR must be produced with this
  version to reproduce byte-identical outputs.
- **IDA Pro 9.4 with Hex-Rays**, through idalib (`PYTHONPATH=$IDADIR/idalib/python`). Use a fresh IDB per binary and
  turn Lumina off; use a clean `IDAUSR` with `AutoUseLumina` disabled, because Lumina renames functions and changes the
  output.
- **Ghidra 12.2 with JDK 25**, only for the frontend ablation.
- **Baselines.** Run `bash third_party/fetch_third_party.sh baselines`. The container definitions are under
  `third_party/binary_function_similarity/overlay/containers/` (GMN, GNN-s2v, Asm2vec, FSS, Catalog1).
- **Zero-shot models.** Run `bash third_party/fetch_third_party.sh clap qwen`. Obtain DEJINA from its authors (see the
  script).

## Lift settings

Lift settings are recorded per dataset in `workspace/data/*/NOTES.txt`. The lifter reads these environment variables:

- `REGRAPH_DECOMPILE_SKIP`: functions to skip before Hex-Rays, for builds where Hex-Rays hangs.
- `REGRAPH_ROTATE_FIX`: functions whose clang -O0 rotates are rewritten before Hex-Rays optimizes them (for example,
  `sm3_process_block` in coreutils cksum).
- `REGRAPH_VERIFY_TIMEOUT`, `REGRAPH_LLVM_AS`.

The names keep the historical `REGRAPH_` prefix because the frozen lifter reads them.

- **Cluster lift driver.** With the frozen lifter, leave `LIFT_SOURCE_ROOT` unset in `Scripts/cluster/lift_one.py`. It
  adds `--source-elf`, an option of a later lifter version that was not used for the data.
- **MG tier.** Run `Scripts/lifter_versions/mg/ida2llvm_generated.py`. It imports the `ida2llvm.py` in the same
  directory, and the MG data was lifted with that version (`lifter_id 765267244efa5460`).

## Where each result comes from

| Result | Code (under `experiments/exp/` unless noted) |
|---|---|
| Test pools and candidate lists (all methods share them) | `s3/run_protocol.sh` (Talos selections, seed 11) -> `s3/pool_dataset1.py`, `s3/pool_coreutils.py` -> `s3/publish_lists.sh` (`s3/sample.py`, seed 42, Pool100 and Pool10000) |
| Scoring | `Scripts/scoring/score_candidates.py <lists>/<subset> <embeddings.npy> <out> <label>`. Signature methods: `baselines/scripts/score.py` |
| Main retrieval table: original binary vs Oc `.re` / Oc IR | ReLL: `Scripts/train/train_test_fused_opt.sh`, `scripts/train_level.sh`, `rell/`. GMN, GNN-s2v, Asm2vec: `baselines/scripts/{features.py,train_pve.sh,test_pve.sh,score.py}`. Catalog1, FSS: `baselines/scripts/signatures_local.sh`, `sig_*.sh`. HermesSim: `hermessim/`, `s6_hermes/`. CLAP: `code/clap_dejina/{extract,embed}.py`. DEJINA: `dejina/`. Qwen3-Embedding: `qwen_clap/scripts/build_qwen_sets.py`, `code/qwen_eval/embed_qwen.py` |
| Re-optimization levels (O0 .. Oc) | `Scripts/train/` (one ReLL model per level), `relevel/`, `baselines/scripts/relevel_sig.sh` |
| IR edit distance per level | `irnorm/` (normalization, distances), `irdist_viz/` (figures); pair sampling and text: `Scripts/cluster/irsim/` |
| Lifting vs optimization ablation (rev.ng EIR, MG tier) | `eir/ablation/`, `eir/pkg/`, `mgen/`, `Scripts/cluster/eir/` |
| Frontend ablation (Hex-Rays vs Ghidra) | `ghidra_scores/` (`score_ghidra.sh`, `tables.py`). Qwen on Ghidra Oc IR: `ghidra_ir/` |
| Inlining ablation | `s3_inline/` (pools, common-function subset, remapped lists, tables; run order in `s3_inline/README.md`); `experiments/exp_inline/` (retraining and scoring) |
| BinDiff | `bindiff/scripts/` |
| Vulnerability search | `vuln/scripts/` |
| Dataset construction | `code/dataset1_rebuild/` (Talos Dataset-1 rebuilt with inlining and IPA clones off; `README.md`), `code/coreutils_build/` (coreutils 9.5, Debian 13 container) |

## Invariants (do not change)

- **Candidate lists.** PCG64 seed 42, Pool100 (1 positive + 99 negatives) and Pool10000. Every method is scored on the
  same published lists. Talos selections use seed 11. Training seeds are 11.
- **Scorer.** Never edit `Scripts/scoring/score_candidates.py` (sha256 `1866e945...`). Reported metrics are R@1 and
  untruncated MRR, not AUC.
- **GMN** is scored at Pool100 only: it matches every pair, about 1e9 matchings per task at Pool10000.
- **Tasks.** They are defined on the original binaries:
  - XA: ISA family differs; bitness, compiler, version and optimization level are equal.
  - XO: optimization level differs; everything else is equal.
  - XC: compiler differs (gcc vs clang); optimization level, ISA family and bitness are equal.
  - XM: any other build.
- **Recompilation.** `.re` objects are 32-bit sources compiled to x86 and 64-bit sources compiled to x86-64, because the
  lifted IR keeps the pointer width of the original binary.
- **Frozen files.** Do not edit the lifters. Their hash is the `lifter_id` recorded in the data.

## Checks

```bash
uv run python -m pytest tests -q        # 425 pass; 40 are skipped without IDA
```

The smoke test `tests/test_scorer_smoke.py` builds a synthetic list set and checks that the scorer gives rank 1 to an
identical positive and the last rank to an opposite one.

## Compute

The original runs used one workstation (16 cores, one RTX 5090), four GPU / CPU hosts and a Slurm cluster:

- **Lifting and dataset building** ran on the cluster. There are thousands of builds, and IDA runs single-threaded per
  build.
- **Training, embedding and scoring** ran on the workstation and the GPU hosts.
- **Pool sizes.** The coreutils test pool (45,707 functions) is small enough for a single GPU. The Dataset-1 pool
  (464,949 functions; 699,776 in the inlining build) is where the multi-GPU queues under `qwen_clap/scripts` and
  `experiments/exp_inline/qwen_clap` were used.
