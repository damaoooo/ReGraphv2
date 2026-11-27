#!/usr/bin/env bash
# S5: Dataset-1 Oc .re signatures (FSS hashing with 2 CPUs while the original-group extraction uses 6), Pool100, then
# Pool10000 for FSS/Catalog1 (minutes per task).
B=/artifact/rell/workspace/exp/baselines
FSS_CPUS=2 bash $B/scripts/signatures_local.sh dataset1 Oc > $B/logs/sig_dataset1_Oc.log 2>&1; echo $? > $B/logs/sig_dataset1_Oc.exit
