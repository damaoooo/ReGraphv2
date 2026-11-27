#!/usr/bin/env bash
# S12 HermesSim pcode preprocessing with the training vocabulary of the arm. Only the SOG vocabulary was delivered
# (hermessim/<arm>/pcode_sog/{opc_counter,opc_occurs,opcodes_dict}.json) and preprocessing_pcode.py wants a dict for
# ISCG/TSCG too, so the first group runs in --training mode: SOG's mapping is rebuilt from the cached counters
# (deterministic, ties by token) and must hash-equal the delivered opcodes_dict.json (checked; abort otherwise); ISCG/TSCG
# get throw-away dicts from the vuln data (never used: only SOG is scored). Later groups load the dicts.
# The register-token family normally comes from '<arch><bits>-' file names, which the vuln binaries do not have, so it is
# set per group with --force-arch: original = {arm: NETGEAR + openssl arm32, mips: TP-Link + openssl mips32,
# x: openssl x86 + x64}; Oc .re = x (as in the main runs). One split per group: vuln_<family>.  usage: run_hermes_pp.sh <original|Oc>
set -uo pipefail
A=$1
V=/artifact/rell/workspace/exp/vuln
T=$V/hermes
H=/artifact/HermesSim-cluster
PY=/home/user/miniconda3/envs/hermessim/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HERMES_WORKERS=4 PYTHONDONTWRITEBYTECODE=1
O=$T/pcode/$A
R=/artifact/rell/workspace/data/hermessim/$A/pcode_sog
mkdir -p $O/pcode_sog
cp $R/opc_counter.json $R/opc_occurs.json $O/pcode_sog/
want=$(sha256sum < $R/opcodes_dict.json | cut -d' ' -f1)
first=1
if [ $A = Oc ]; then groups="x"; else groups="arm mips x"; fi
for fam in $groups; do
  G=$T/lift_groups/$A/$fam
  mkdir -p $G
  case $A:$fam in
    original:arm)  pats="NETGEAR_R7000 openssl_1.0.2d_arm32" ;;
    original:mips) pats="TP-Link_Deco-M4 openssl_1.0.2d_mips32" ;;
    original:x)    pats="openssl_1.0.2d_x86 openssl_1.0.2d_x64" ;;
    Oc:x)          pats="NETGEAR_R7000 TP-Link_Deco-M4 openssl_1.0.2d_" ;;
  esac
  for p in $pats; do
    for f in $T/lift/$A/*${p}*_acfg_disasm.json.gz; do ln -sfn $f $G/; done
  done
  tr=(); [ $first = 1 ] && tr=(--training)
  nice $PY -B $H/preprocess/preprocessing_pcode.py "${tr[@]}" --freq-mode -f pkl --force-arch $fam -s vuln_$fam -i $G -o $O \
    > $V/logs/hermes_pp_${A}_$fam.log 2>&1
  echo "$A $fam pp exit $? ($(ls $G | wc -l) binaries)"
  if [ $first = 1 ]; then
    got=$(sha256sum < $O/pcode_sog/opcodes_dict.json | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then echo "SOG vocabulary == delivered ($want)"; else echo "SOG vocabulary DIFFERS: $got vs $want"; exit 1; fi
    first=0
  fi
done
