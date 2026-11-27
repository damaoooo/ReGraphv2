#!/bin/bash
# Normalized-IR distances (workstation request 2026-11-04): same pairs and texts as the R2 irsim run (XO/XM/XV/NEG) and
# the v2 run (XA/XC/NEG), text form = irnorm.normalize (+ keep_decls variant). Reads the pairs dirs; writes only
# under $O. Usage:
#   sbatch --array=0-27 irsim_norm.sbatch dist      # 2 datasets x 2 runs x 7 levels
#   sbatch irsim_norm.sbatch summary                 # both datasets, after all dist tasks
# Paths are the ones used by irsim_d1 / irsim_cu / irsim_v2; adjust IRSIM_TEXT for coreutils if the R2 text dir
# is still packed (the v2 run used the unpacked copy /scratch/user/R2S2/irsim_v2/cu_text, same content).
#SBATCH -p workq --exclusive -N1 --cpus-per-task=384 --mem=0 -t 12:00:00 -J r2-irnorm -o /scratch/user/R2S2/irnorm/logs/%x-%j-%a.out
set -euo pipefail
export OMP_NUM_THREADS=1
C=/scratch/user/R2S2/irnorm/code O=/scratch/user/R2S2/irnorm/out PY=/scratch/user/iops/venvs/irsim/bin/python
LEVELS=(O0 Oc O3 O1 O2 Os Oz)
D1_TEXT=/scratch/user/R2-irsim/Dataset-1/text CU_TEXT=/scratch/user/R2S2/irsim_v2/cu_text
declare -A PAIRS=([d1_v1]=/scratch/user/R2-irsim/Dataset-1/pairs [d1_v2]=/scratch/user/R2-irsim-v2/Dataset-1/pairs
                  [cu_v1]=/scratch/user/R2-irsim/coreutils/pairs [cu_v2]=/scratch/user/R2-irsim-v2/coreutils/pairs)
case $1 in
dist)
  RUNS=(d1_v1 d1_v2 cu_v1 cu_v2); t=$SLURM_ARRAY_TASK_ID
  R=${RUNS[$((t / 7))]} L=${LEVELS[$((t % 7))]}
  if [[ $R == d1_* ]]; then export IRSIM_TEXT=$D1_TEXT; else export IRSIM_TEXT=$CU_TEXT; fi
  $PY $C/compute_dist_norm.py --pairs-dir ${PAIRS[$R]} --out-dir $O/$R --level $L --workers 384 ;;
summary)
  $PY $C/summarize_norm.py --v1-pairs ${PAIRS[d1_v1]} --v1-dist $O/d1_v1 --v2-pairs ${PAIRS[d1_v2]} --v2-dist $O/d1_v2 \
      --out $O/Dataset-1 --dataset Dataset-1
  $PY $C/summarize_norm.py --v1-pairs ${PAIRS[cu_v1]} --v1-dist $O/cu_v1 --v2-pairs ${PAIRS[cu_v2]} --v2-dist $O/cu_v2 \
      --out $O/coreutils --dataset coreutils ;;
esac
