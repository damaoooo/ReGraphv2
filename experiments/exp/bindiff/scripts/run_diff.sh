#!/usr/bin/env bash
# plan S8: bindiff --primary O0 --secondary O3 over <ds>/jobs/diff.tsv, resume-safe (skips finished outputs), 1800 s
# timeout per pair, low priority (local CPU is shared: at most 4 workers, nice 15).
# Failures -> <ds>/logs/diff.failed; progress -> <ds>/logs/diff.log; exit code -> <ds>/logs/diff.exit.
# usage: run_diff.sh <ds> [workers]
W=$HOME/Downloads/rell/workspace/exp/bindiff/$1 workers=${2:-4}
export W
mkdir -p "$W/logs" "$W/diff/orig" "$W/diff/re"
one_diff() {
    p=$1 s=$2 o=$3
    name="$(basename "$p" .BinExport)_vs_$(basename "$s" .BinExport).BinDiff"
    [[ -s $o/$name ]] && return 0
    [[ -s $p && -s $s ]] || { echo -e "$p\t$s\tmissing BinExport" >>"$W/logs/diff.failed"; return 0; }
    timeout 1800 bindiff --primary="$p" --secondary="$s" --output_dir="$o" >/dev/null 2>>"$W/logs/diff.stderr" ||
        echo -e "$p\t$s\texit $?" >>"$W/logs/diff.failed"
}
export -f one_diff
echo "$(date +%F' '%T) start diff, $(wc -l <"$W/jobs/diff.tsv") jobs, $workers workers" >>"$W/logs/diff.log"
tr '\t' '\n' <"$W/jobs/diff.tsv" | xargs -d '\n' -n 3 -P "$workers" nice -n 15 bash -c 'one_diff "$@"' _
rc=$?
echo "$(date +%F' '%T) done diff rc=$rc" >>"$W/logs/diff.log"
echo $rc >"$W/logs/diff.exit"
