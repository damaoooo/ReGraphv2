#!/usr/bin/env bash
# CLAP zero-shot (code/clap_dejina/embed.py, unchanged, as S7 / clap_relevel.sh) for Dataset-1:
#  inline:   clap-export-inline -> merge to the inline pool -> score on the inline lists and the common lists (inline rows)
#  noinline: the main CLAP embeddings are not on disk any more -> recompute from data/clap-export, CHECK against the
#            published clap_zs_<V> coreutils results (scores_verify/), then score the common lists (main rows)
set -uo pipefail
I=/artifact/rell/workspace/exp_inline; E=${I%_inline}; D=${I%/exp_inline}/data
PY=/artifact/rell/.venv/bin/python; SC=/artifact/rell/Scripts/scoring/score_candidates.py; CD=$E/code/clap_dejina
fix_zero() { $PY - "$1" <<'PYX'
import sys, numpy as np
e = np.load(sys.argv[1], mmap_mode='r+'); z = np.where(~e.any(1))[0]; rng = np.random.default_rng(0)
for i in z: v = rng.standard_normal(e.shape[1]).astype(np.float32); e[i] = v / np.linalg.norm(v)
e.flush(); print('zero rows replaced', len(z))
PYX
}
cd $CD
for V in original Oc; do
  # inline
  out=$I/clap/emb/inline_dataset1_$V; n=699776
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed clap $D/clap-export-inline/dataset1_inline_$V/$V $out && \
  $PY embed.py merge ${out}_pool $out --full-size $n && fix_zero ${out}_pool/full_embeddings.npy && \
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline/dataset1 ${out}_pool/full_embeddings.npy $I/scores/by_label clap_zs_$V --device cuda && \
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_inline/dataset1 ${out}_pool/full_embeddings.npy $E/scores/cpu_seed42_inline_common/inline clap_zs_$V --device cuda \
    && echo "inline $V done $(date -Is)" || echo "inline $V FAIL"
  # noinline (recompute of the main embeddings)
  out=$I/clap/emb/main_dataset1_$V; n=464949
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 nice taskset -c 0-7 $PY embed.py embed clap $I/clap/src_main_dataset1_$V $out && \
  $PY embed.py merge ${out}_pool $out --full-size $n && fix_zero ${out}_pool/full_embeddings.npy && \
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42/dataset1 ${out}_pool/full_embeddings.npy $I/scores_verify clap_zs_$V --device cuda && \
  CUDA_VISIBLE_DEVICES=0 $PY $SC $E/lists/cpu_seed42_inline_common_on_main/dataset1 ${out}_pool/full_embeddings.npy $E/scores/cpu_seed42_inline_common/noinline clap_zs_$V --device cuda \
    && echo "noinline $V done $(date -Is)" || echo "noinline $V FAIL"
done
echo "ALL DONE $(date -Is)"
