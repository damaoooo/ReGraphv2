#!/usr/bin/env bash
# DEJINA zero-shot for the inline ablation (code/clap_dejina/embed.py unchanged, as exp/dejina/run_dejina.sh), local 5090.
#  noinline: the main DEJINA pool embeddings (exp/dejina/emb/<ds>_<V>_pool) -> common lists (DEJINA rule, main rows)
#  inline:   embed dejina-pseudo-inline -> merge to the inline pool -> zero-row check (failed rows are outside the DEJINA
#            pools, so only those may be zero) -> score on cpu_seed42_inline_dejina and on the common lists (inline rows)
set -uo pipefail
I=/artifact/rell/workspace/exp_inline; E=${I%_inline}; D=${I%/exp_inline}/data
PY=/artifact/rell/.venv/bin/python; SC=/artifact/rell/Scripts/scoring/score_candidates.py; CD=$E/code/clap_dejina
C=$E/scores/cpu_seed42_inline_common
check_zero() { $PY - "$1" "$2" <<'PYX'
import sys, numpy as np
e = np.load(sys.argv[1], mmap_mode='r'); rows = np.load(sys.argv[2]).astype(np.int64)
z = np.where(~np.asarray(e[rows]).any(1))[0]
print('pool rows', len(rows), 'zero rows inside the DEJINA pool', len(z)); sys.exit(1 if len(z) else 0)
PYX
}
for ds in coreutils dataset1; do
  for V in original Oc; do
    lab=dejina_zs_$V
    # noinline side: main embeddings, common lists on main rows
    CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_dejina_on_main/$ds $E/dejina/emb/${ds}_${V}_pool/full_embeddings.npy \
      $C/noinline $lab --device cuda > logs/score_common_noinline_${ds}_$V.log 2>&1 && echo "noinline common $ds $V done" || echo "noinline common $ds $V FAIL"
    # inline side
    n=$($PY -c "import pandas as pd;print(len(pd.read_parquet('$E/pools-inline/$ds/keys.parquet', columns=['row'])))")
    out=$I/dejina/emb/inline_${ds}_$V
    (cd $CD && HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 8-15 $PY embed.py embed dejina $D/dejina-pseudo-inline/${ds}_inline_$V/$V $out) > logs/embed_${ds}_$V.log 2>&1 && \
    $PY $CD/embed.py merge ${out}_pool $out --full-size $n > logs/merge_${ds}_$V.log 2>&1 && \
    check_zero ${out}_pool/full_embeddings.npy $E/pools-inline-dejina/$ds/pool_rows.npy && \
    CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_dejina/$ds ${out}_pool/full_embeddings.npy $I/scores/by_label_dejina $lab --device cuda > logs/score_inline_${ds}_$V.log 2>&1 && \
    CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_dejina_on_inline/$ds ${out}_pool/full_embeddings.npy $C/inline $lab --device cuda > logs/score_common_inline_${ds}_$V.log 2>&1 \
      && echo "inline $ds $V done $(date -Is)" || echo "inline $ds $V FAIL"
  done
done
echo "ALL DONE $(date -Is)"
