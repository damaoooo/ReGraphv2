#!/usr/bin/env bash
# List every build cell the Talos scripts would run: dry-run the top-level loops of each library_compilation script
# with every do_* function replaced by a stub that prints its arguments.
# Output (stdout, TSV): project  script  function  version  opt
T="/artifact/rell/baseline/binary_function_similarity/Binaries/Compilation scripts/library_compilation"
for dir in "$T"/*/; do
  proj=$(basename "$dir")
  for script in "$dir"*.sh; do
    s=$(basename "$script")
    fns=$(grep -oE '^function (do_[A-Za-z0-9_]+)' "$script" | awk '{print $2}')
    [ -z "$fns" ] && continue
    stubs=$(for f in $fns; do printf '%s() { printf "%%s\\t%%s\\t%%s\\t%%s\\t%%s\\n" "%s" "%s" "%s" "$1" "$2"; }\n' "$f" "$proj" "$s" "$f"; done)
    loops=$(awk 'f||/^for /{f=1; print}' "$script")
    bash -c "$stubs
exit() { :; }
$loops" 2>/dev/null
  done
done
