#!/bin/bash
# Temporary artifact-only validation; restore from pre-audit git after completion.
set -euo pipefail
cd /home/user
bash redteam/run_validation.sh
