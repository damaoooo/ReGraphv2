#!/usr/bin/env bash
# 2026-11-10: run_diff.sh for diff_re<V>.tsv (same bindiff call, 1800 s timeout, resume-safe). usage: run_diff_relevel.sh <ds> <O0|O3> [workers]
W=$HOME/Downloads/rell/workspace/exp/bindiff/$1 V=$2 workers=${3:-12}
export W V
mkdir -p "$W/logs" "$W/diff/re$V"
one_diff() {
    p=$1 s=$2 o=$3
    name="$(basename "$p" .BinExport)_vs_$(basename "$s" .BinExport).BinDiff"
    [[ -s $o/$name ]] && return 0
    [[ -s $p && -s $s ]] || { echo -e "$p\t$s\tmissing BinExport" >>"$W/logs/diff_re$V.failed"; return 0; }
    timeout 1800 bindiff --primary="$p" --secondary="$s" --output_dir="$o" >/dev/null 2>>"$W/logs/diff_re$V.stderr" ||
        echo -e "$p\t$s\texit $?" >>"$W/logs/diff_re$V.failed"
}
export -f one_diff
tr '\t' '\n' <"$W/jobs/diff_re$V.tsv" | xargs -d '\n' -n 3 -P "$workers" nice -n 15 bash -c 'one_diff "$@"' _
echo "done diff re$V $(date -Is)"
