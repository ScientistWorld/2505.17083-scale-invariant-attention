#!/bin/bash
# TEMPORARY (red-team audit job): restored from git at the end of the iteration.
set -uo pipefail
cd /home/user
nvidia-smi -L 2>/dev/null || true
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), sys.version)"
PY=python bash redteam/run_all.sh
