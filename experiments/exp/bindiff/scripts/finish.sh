#!/usr/bin/env bash
# S8 finish: after both diff runs exit, check every BinDiff db opens and has a similarity (a corrupt file is moved
# aside and its pair re-diffed once), then write the tables: aggregate_{coreutils,dataset1}.py and paper_tables.py.
# Exit code -> bindiff/finish.exit.
B=$HOME/Downloads/rell/workspace/exp/bindiff
PY=/artifact/rell/.venv/bin/python
until [ -f $B/dataset1/logs/diff.exit ]; do sleep 120; done
for ds in coreutils dataset1; do
  nice -n 15 $PY - "$B/$ds" <<'EOF'
import sqlite3, sys
from pathlib import Path
bad = []
for f in sorted(Path(sys.argv[1]).glob('diff/*/*.BinDiff')):
    try:
        con = sqlite3.connect(f'file:{f}?mode=ro', uri=True); con.execute('select similarity from metadata').fetchone(); con.close()
    except Exception as e:
        bad.append(f); f.rename(f.with_suffix('.BinDiff.corrupt'))
print(sys.argv[1], 'corrupt:', len(bad))
EOF
  bash $B/scripts/run_diff.sh $ds 3   # re-diffs only the moved-aside pairs (resume-safe)
done
cd $B/scripts
nice -n 15 $PY aggregate_coreutils.py --by comp --archs arm32,arm64,mips32,mips64,x86,x64 > /dev/null &&
nice -n 15 $PY aggregate_coreutils.py --by comp --ppc64-prefix > /dev/null &&
nice -n 15 $PY aggregate_dataset1.py --by comp > /dev/null &&
nice -n 15 $PY aggregate_dataset1.py --by proj > /dev/null &&
nice -n 15 $PY paper_tables.py > /dev/null
echo $? > $B/finish.exit
