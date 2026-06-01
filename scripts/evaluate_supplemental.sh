#!/bin/bash
# Evaluate supplemental artifacts that are not part of the official
# paper-number scoring contract. This intentionally does not write
# scoring/scores.json, which is reserved for experiments in reference.json.

set -e

cd /home/user

ARTIFACT="${1:-outputs/tiny_lm/metrics.json}"
OUT="${2:-scoring/supplemental_tiny_lm.json}"

python eval/evaluate_attention.py \
    --artifact "__missing_attention_artifact__.json" \
    --lm-artifact "$ARTIFACT" \
    --out "$OUT"
