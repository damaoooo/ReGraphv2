# Provenance of the code that produced the delivered data

Some files must stay byte-identical to the versions that produced the data and scores, because their hash is
recorded in the outputs:

- The lifters print `lifter_id` into every `.ll` header and `.ll.lift.json`.
- The scorer records its `script_sha256` in every score `MANIFEST.json`.

`tests/` and the artifact checks verify these hashes. Do not edit these files. If you must change one, give it a new
name.

| File | sha256 (first 16) | Role |
|---|---|---|
| `Scripts/ida2llvm.py` | `90d6cf0a316af66d` | Hex-Rays lifter. Used for all Dataset-1 and coreutils data (main and inlining builds). `lifter_id = sha256(file)[:16]` |
| `Scripts/lifter_versions/ida2llvm_f777931.py` | `21aa54dae5fb8647` | Same lifter with one fix: it rebuilds the special frame members that Hex-Rays deletes. Used only for the 46 Dataset-1 arm32-gcc builds that fail with the main version (47 in the inlining build) |
| `Scripts/ida2llvm_generated.py` | `7762506930a464e0` | Earliest-microcode (MMAT_GENERATED) lifter. Used for the "MG" tier of the frontend ablation |
| `Scripts/lifter_versions/mg/ida2llvm.py` (+ a copy of `ida2llvm_generated.py`) | `f5a14cb635ee832e` | The `ida2llvm.py` that the MG lifter imported when the MG data was produced. `LIFTER_ID = sha256(ida2llvm_generated.py + ida2llvm.py)[:16]` = `765267244efa5460` when run from this directory. Not used for any other data |
| `Scripts/ghidra2llvm.py` + `Scripts/ghidra2llvm_raw.py` | `7f55f1170dc8aa71` / `4b3e130f3a7dbe4a` | Ghidra P-Code lifter (high and raw modes). `LIFTER_ID 96db0462b7d6f5b8` is the hash of `ghidra2llvm.py`, `ghidra2llvm_raw.py`, `ghidra/PcodeDumpV2.java` and `pcode2llvm.py` together |
| `Scripts/pcode2llvm.py` | `b7247cf45166a522` | Earlier Ghidra backend of `pipeline.py --lifter-backend ghidra` |
| `Scripts/scoring/score_candidates.py` | `1866e945be4fb471` | The only scorer used for every method (R@1, untruncated MRR, Pool100 / Pool10000) |

The rest of the data-generation code is functionally identical to the versions that ran:

- **Re-optimization, extraction and recompilation** (`Scripts/task2_reoptimize.py`, `task3_extract.py`,
  `task4_recompile.py`, `split_functions.py`, `Scripts/cluster/*`). Since the data was produced, `task2_reoptimize.py`
  only gained the ppc file-name patterns, and `split_functions.py` / `select_functions.py` only gained stricter input
  validation.
- **Lifter unit tests.** `tests/test_ida2llvm_abi.py` is the version that matches the frozen lifter. Later lifter fixes
  that were not used for any data are not included.
- **Experiment scripts** under `experiments/` are the scripts that produced the scores. The only change is that
  absolute paths were rewritten to `/artifact/rell`. Therefore the `script_sha256` recorded in old `MANIFEST.json` files
  of the candidate lists differs from the hash of the files here.
- **`Scripts/scoring/sample_candidates.py` / `test_candidates.py`** are the portable copies of the sampler: same
  sampling code, no hard-coded input paths. Callers set `KEYS` / `TALOS_ROWS`, as `experiments/exp/s3/sample.py` does.

Third-party code is not redistributed. `third_party/fetch_third_party.sh` pins the upstream commits and model
snapshots that were used. `third_party/binary_function_similarity/overlay` holds only the files we added to or changed
in the Cisco Talos baseline repository (MIT, see `LICENSE.upstream`).
