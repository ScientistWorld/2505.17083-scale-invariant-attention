#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python method/run_attention_analysis.py "$@"
python method/tiny_lm_experiment.py
bash scripts/evaluate.sh outputs/attention_analysis/metrics.json
