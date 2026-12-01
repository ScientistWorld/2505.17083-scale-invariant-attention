#!/bin/bash
# Reproduce the reference end to end (needs one GPU, ~1 hour; data from
# scripts/download.sh must already be present):
#   1. train the paper's method and the five baselines (identical pipeline);
#   2. score them on the development and hidden test splits;
#   3. regenerate the unscored Gaussian-logit diagnostic.
set -euo pipefail
cd /home/user
bash scripts/method.sh
for b in p_rope logn_p_rope rope alibi nope; do
    bash scripts/baseline.sh "$b"
done
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
bash scripts/evaluate.sh
python method/run_attention_analysis.py
bash scripts/evaluate_supplemental.sh
