#!/usr/bin/env bash
# S5: Dataset-1 original signatures (FSS hashing 4 CPUs), Pool100, then Pool10000 for FSS/Catalog1.
B=/artifact/rell/workspace/exp/baselines
FSS_CPUS=4 bash $B/scripts/signatures_local.sh dataset1 original > $B/logs/sig_dataset1_original.log 2>&1; echo $? > $B/logs/sig_dataset1_original.exit
bash $B/scripts/sig_p10000.sh dataset1 original
