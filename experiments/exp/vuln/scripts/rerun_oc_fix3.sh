#!/usr/bin/env bash
# S12 Oc-arm rerun on the c25aced (lifter_id 11a591a2889aa4e6) artifacts lift_fix3 / bc_Oc_fix3 / re_Oc_fix3.
# Talos features (talos/out_Oc) and the pool must already be rebuilt (run_talos.sh Oc; build_pool.py).
# CPU lanes run in parallel (<= 8 threads together), GPU stages one after another. Pre-fix3 outputs: archive_Oc_pre_fix3/.
set -uo pipefail
V=/artifact/rell/workspace/exp/vuln
S=$V/scripts
P=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
R=/artifact/rell/.venv/bin/python
log() { echo "$(date +%T) $*"; }
$P $S/vuln_features.py Oc || exit 1
$P - <<EOF || exit 1
import pandas as pd
a = pd.read_csv('$V/pool/rows.csv', keep_default_na=False)
b = pd.read_csv('$V/archive_Oc_pre_fix3/pool/rows.csv', keep_default_na=False)
c = ['row', 'role', 'target', 'qarch', 'func_name', 'idb_path', 'fva_orig']
assert a[c].equals(b[c]), 'row ids changed: original-arm features would no longer line up'
print('rows unchanged on the original side:', len(a))
EOF
lane_talos() {  # 4 threads: GMN / s2v / GMN pairs / signatures / Asm2vec
  bash $S/run_gmn_s2v.sh Oc && bash $S/run_gmn.sh Oc && bash $S/run_sig.sh Oc && bash $S/run_asm2vec.sh Oc
  log "lane talos done"
}
lane_ida() {  # 2-3 threads: CLAP / DEJINA exports, then HermesSim lift + preprocessing
  $P $S/make_ida_plans.py Oc && WORKERS=2 bash $S/run_ida_exports.sh
  /home/user/miniconda3/envs/hermessim/bin/python $S/hermes_vuln_prep.py Oc > /dev/null && bash $S/run_hermes_lift.sh Oc && bash $S/run_hermes_pp.sh Oc
  log "lane ida/hermes done"
}
lane_ir() {  # 2 threads: ReLL fused + corpus text, inference set, Qwen pools
  mkdir -p $V/bc_rell/test/vuln
  for f in $V/bc_Oc_fix3/vuln/*; do ln -sfn $f $V/bc_rell/test/vuln/; done
  ls $V/bc_rell/test/vuln | grep '\.ll$' | sed 's#^#test/vuln/#' > $V/logs/list_rell.txt
  mkdir -p $V/rell/tmp
  (cd $V && TMPDIR=$V/rell/tmp nice $R code/regraph/Scripts/cluster/fused_task3.py --bc-root bc_rell --list logs/list_rell.txt \
     --out rell/fused --workers 2 --max-open-modules 2 > logs/rell_fused.log 2>&1) || return 1
  (cd $V && TMPDIR=$V/rell/tmp nice $R code/regraph/Scripts/cluster/corpus_text.py --bc-root bc_rell --list logs/list_rell.txt \
     --out rell/corpus --workers 2 --max-open-modules 2 > logs/rell_corpus.log 2>&1) || return 1
  nice $R $S/rell_build.py > $V/logs/rell_build.log 2>&1 || return 1
  $R $S/qwen_sets_vuln.py asm_norm_Oc && $R $S/qwen_sets_vuln.py oc_ir_canon
  log "lane ir done"
}
lane_talos & lane_ida & lane_ir &
wait
log "cpu lanes done"
bash $S/run_rell_infer.sh
bash $S/run_qwen.sh
bash $S/run_hermes_infer.sh
bash $S/run_clap_dejina_emb.sh
bash $S/run_sims.sh
$P $S/rank_vuln.py
log "all done"
