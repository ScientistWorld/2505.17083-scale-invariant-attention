#!/bin/bash
# Temporary audit job; original entry point is archived and will be restored.
set -euo pipefail
cd /home/user
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
PY=python bash redteam/run_all.sh
