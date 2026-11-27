#!/usr/bin/env bash
# usage: run_lift.sh <dataset> <workers>
ds=$1 n=${2:-28}
E=/artifact/rell/workspace/exp/mgen
tail -n +2 $E/${ds}_test_builds.tsv | cut -f1 | xargs -P $n -I{} nice bash $E/lift_one.sh $ds {}
echo "ALL DONE $ds $(date -Is)"
