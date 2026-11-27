#!/usr/bin/env bash
# S8: coreutils first (fast), then Dataset-1; 3 workers (the S9 analyses use the 4th thread) on the shared local CPU.
bash $HOME/Downloads/rell/workspace/exp/bindiff/scripts/run_diff.sh coreutils 3
bash $HOME/Downloads/rell/workspace/exp/bindiff/scripts/run_diff.sh dataset1 3
