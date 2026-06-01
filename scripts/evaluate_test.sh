#!/bin/bash
# Held-out test-slice scoring entry point. Mirrors scripts/evaluate.sh
# argument shape while writing only scoring/scores_test.json.

set -e

cd /home/user

mkdir -p scoring

ARTIFACT="${1:-outputs/attention_analysis/metrics.json}"
LM_ARGS=()
if [ -n "${2:-}" ]; then
    LM_ARGS=(--lm-artifact "$2")
fi

python eval/test/evaluate.py --artifact "$ARTIFACT" "${LM_ARGS[@]}" --train-scores scoring/scores_train.json --out scoring/scores_test.json
