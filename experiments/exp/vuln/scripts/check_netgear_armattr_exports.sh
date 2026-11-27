#!/usr/bin/env bash
# Verify that the NETGEAR Oc CLAP / DEJINA exports are unchanged when the database comes from the fixed-lifter .re
# (re_Oc_armattr; rell.ida job talos/out_Oc_armattr). Exports NETGEAR only, with the same plan rows and the original's keep
# list, into ida_armattr/, then compares the per-function texts with ida/{clap,dejina}/Oc.
set -euo pipefail
V=/artifact/rell/workspace/exp/vuln
PY=/artifact/rell/baseline/binary_function_similarity_rell/.venv/bin/python
export IDADIR=/home/user/ida-pro-9.4 PYTHONPATH=/home/user/ida-pro-9.4/idalib/python IDAUSR=$V/idausr
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 TMPDIR=$V/ida/tmp
K=9403ada27d58552c3b6c
O=$V/ida_armattr
mkdir -p $O/idbs $O/tmp
$PY -c "
import json; p=json.load(open('$V/ida/Oc/plan.json')); json.dump({'vuln': {'$K': p['vuln']['$K']}}, open('$O/plan.json','w'))"
ln -sfn $(ls $V/talos/out_Oc_armattr/$K/attempt-*/*.i64) $O/tmp/$K.i64
tar -I zstd -chf $O/idbs/vuln.tar.zst -C $O/tmp $K.i64
mkdir -p $O/clap $O/dejina
cp -r $V/ida/clap/keep $O/clap/
$PY /artifact/rell/workspace/exp/qwen_clap/clap_pkg/clap_export.py run Oc $O/plan.json $O/idbs $O/clap --workers 1 > $O/clap.log 2>&1
$PY /artifact/rell/workspace/exp/dejina/dejina_pkg/dejina_export.py run Oc $O/plan.json $O/idbs $O/dejina --workers 1 --keep-dir $O/clap/keep > $O/dejina.log 2>&1
$PY - <<EOF
import json
for m, f in [('clap', 'asm'), ('dejina', 'code')]:
    old = {r['i']: r.get(f, r.get('failed')) for r in map(json.loads, open('$V/ida/' + m + '/Oc/vuln.jsonl')) if r['key'] == '$K'}
    new = {r['i']: r.get(f, r.get('failed')) for r in map(json.loads, open('$O/' + m + '/Oc/vuln.jsonl'))}
    print(m, 'rows', len(old), len(new), 'differing', sum(old.get(i) != new.get(i) for i in set(old) | set(new)))
EOF
