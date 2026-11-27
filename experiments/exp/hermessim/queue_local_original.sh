#!/usr/bin/env bash
# S6: original-input HermesSim training on the local RTX 5090 (CPUs 0-7), after local ReLL Os finishes.
exec bash /artifact/rell/workspace/exp/hermessim/train_hermes.sh original /artifact/rell/workspace/exp/hermessim \
  /artifact/HermesSim-cluster/.venv/bin/python 0 0-7 \
  /artifact/rell/workspace/exp/rell/runs/os/EXIT_CODE
