#!/usr/bin/env bash
# Inline ablation: build the ISOLATED root workspace/exp_inline for the baseline / Qwen / CLAP pipelines, so nothing of
# the main experiment (exp/baselines/code/runs, exp/baselines/pool, exp/scores, lists/cpu_seed42) is read for inline
# data or written by it. Idempotent: re-run when more inline data arrives (e.g. Dataset-1).
#   exp_inline/baselines/code      copy of exp/baselines/code WITHOUT runs/ (training outputs go to its own runs/)
#   exp_inline/baselines/scripts   copy, paths: workspace/exp -> workspace/exp_inline, data/ida-features -> the inline view
#   exp_inline/{pools,talos}       -> exp/pools-inline, exp/talos-inline
#   exp_inline/{tools,code}        -> exp/tools, exp/code (scorer, sampler, embed scripts; read-only use)
#   exp_inline/lists/cpu_seed42/<ds> -> exp/lists/cpu_seed42_inline/<ds>, plus PUBLISHED.json for score.py
#   exp_inline/qwen_clap/scripts/build_qwen_sets.py  copy, rell paths -> the inline Oc rell sets
#   data/ida-features-inline-view/<std group>/features/*.tar.zst -> the shards of the complete inline parts
set -euo pipefail
W=/artifact/rell/workspace
E=$W/exp; I=$W/exp_inline; V=$W/data/ida-features-inline-view; S=$W/data/ida-features-inline
mkdir -p $I/baselines/{pool,logs} $I/scores $I/lists/cpu_seed42 $I/qwen_clap/{scripts,pools,emb,logs} $V
# code without runs/
rsync -a --exclude runs/ $E/baselines/code/ $I/baselines/code/
mkdir -p $I/baselines/code/binary_function_similarity_rell/runs
# scripts with rewritten roots (only absolute paths that point into exp/ or the main feature delivery)
rsync -a --delete --exclude __pycache__ $E/baselines/scripts/ $I/baselines/scripts/
sed -i -e 's#/workspace/exp\b#/workspace/exp_inline#g' \
       -e "s#workspace/data/ida-features'#workspace/data/ida-features-inline-view'#g" \
       $(find $I/baselines/scripts -maxdepth 1 -type f)
# score.py checks the protocol name of the published lists
sed -i "s#assert pub\['protocol'\] == 'cpu_seed42'#assert pub['protocol'] in ('cpu_seed42', 'cpu_seed42_inline')#" $I/baselines/scripts/score.py
# training on pve: own remote root and container names (never touch the main /data/rell-baselines)
/artifact/rell/.venv/bin/python $E/s3_inline/fix_remote_root.py $I/baselines/scripts  # ALL scripts (train/test/pull/asm2vec)
# features.py: the train/val extraction must work before the dataset's inline test pool exists
/artifact/rell/.venv/bin/python - $I/baselines/scripts/features.py <<'PYP'
import sys
p = sys.argv[1]; s = open(p).read()
a = "    keys = pd.read_parquet(EXP / f'pools/{dataset}/keys.parquet', columns=['row', 'idb_path', 'fva', 're_fva'])"
b = ("    if not (EXP / f'pools/{dataset}/keys.parquet').exists():  # inline: test pool not built yet -> train/val only\n"
     "        return dataset, variant, need\n" + a)
c = "    pool_root = EXP / 'baselines/pool' / dataset / variant\n    header = next("
d = ("    if not (EXP / f'pools/{dataset}/keys.parquet').exists():  # inline: no test pool yet\n"
     "        print('DONE (train/val only, no test pool yet)', group, dict(total), flush=True)\n        return\n" + c)
assert s.count(a) == 1 and s.count(c) == 1, 'features.py anchors changed'
s = s.replace(a, b).replace(c, d); open(p, 'w').write(s); print('features.py patched')
PYP
for l in pools:pools-inline talos:talos-inline tools:tools code:code; do ln -sfn $E/${l#*:} $I/${l%%:*}; done
# Qwen text sets
cp $E/qwen_clap/scripts/build_qwen_sets.py $I/qwen_clap/scripts/
sed -i -e 's#/workspace/exp\b#/workspace/exp_inline#g' -e 's#coreutils-Oc-rell#coreutils-inline-Oc-rell#g' \
       -e 's#Dataset-1-Oc-rell#Dataset-1-inline-Oc-rell#g' $I/qwen_clap/scripts/build_qwen_sets.py
# feature view: standard group names over the complete inline parts
for g in dataset1_original dataset1_Oc coreutils_original coreutils_Oc; do
  src=${g/_/_inline_}; mkdir -p $V/$g/features
  for part in $S/*/; do
    [ -f $part/UPLOAD_COMPLETE.txt ] && [ -d $part/$src/features ] || continue
    for f in $part/$src/features/*.tar.zst; do ln -f $f $V/$g/features/; done  # hard links: zstd refuses to read symlinks
  done
  echo "view $g: $(ls $V/$g/features | wc -l) shards"
done
# published lists for every inline subset that exists
/artifact/rell/.venv/bin/python - <<PY
import hashlib, json, os
from pathlib import Path
E, I = Path('$E'), Path('$I')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
pub = {'protocol': 'cpu_seed42_inline', 'note': 'exp_inline view of lists/cpu_seed42_inline (s3_inline/sample.py)', 'subsets': {}}
for ds in ('dataset1', 'coreutils'):
    src = E / 'lists/cpu_seed42_inline' / ds
    if not (src / 'MANIFEST.json').exists():
        continue
    dst = I / 'lists/cpu_seed42' / ds
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)
    keys = E / 'pools-inline' / ds / 'keys.parquet'
    summ = json.loads((src / 'summary.json').read_text())
    pub['subsets'][ds] = {'keys': f'pools/{ds}/keys.parquet', 'keys_sha256': sha(keys),
                          'manifest_sha256': sha(src / 'MANIFEST.json'), 'tests': 'PASS',
                          'queries': {t: v['queries'] for t, v in summ['tasks'].items()}}
    import pandas as pd  # baselines/pool/<ds>/keys.csv (row,idb_path,fva,re_fva), as the main pool's (checked byte-identical)
    (I / 'baselines/pool' / ds).mkdir(parents=True, exist_ok=True)
    pd.read_parquet(keys)[['row', 'idb_path', 'fva', 're_fva']].to_csv(I / 'baselines/pool' / ds / 'keys.csv', index=False)
(I / 'lists/cpu_seed42/PUBLISHED.json').write_text(json.dumps(pub, indent=1))
print('published subsets:', list(pub['subsets']))
PY
grep -rl "/workspace/exp/" $I/baselines/scripts $I/qwen_clap/scripts && echo "WARNING: main exp paths left" || echo "no main exp paths left in scripts"
