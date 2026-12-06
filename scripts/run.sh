#!/bin/bash
# Reproduce the reference end to end on a compute node (no internet; data from
# scripts/download.sh must be present): train the paper's method and the five
# baselines with the 5-seed protocol, then score the development split, the
# hidden test and the unscored Gaussian diagnostic. Runs already on disk are
# skipped. The hardening audit job of iteration 11 is kept in
# redteam/hardening/ (smoke.sh, train_seeds.py, shortcuts.py, summarize.py).
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
bash scripts/reproduce.sh
