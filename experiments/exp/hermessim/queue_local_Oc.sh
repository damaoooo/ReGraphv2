#!/usr/bin/env bash
# S6: Oc-input HermesSim training on the local RTX 5090 (CPUs 0-7). Moved here from gpu2 GPU1 because the local GPU
# was free first (ReLL Os done, original-input model done); the gpu2 queue was cancelled before it started.
exec bash /artifact/rell/workspace/exp/hermessim/train_hermes.sh Oc /artifact/rell/workspace/exp/hermessim \
  /artifact/HermesSim-cluster/.venv/bin/python 0 0-7 \
  /artifact/rell/workspace/exp/hermessim/outputs/e00_major_original_sog/EXIT_CODE
