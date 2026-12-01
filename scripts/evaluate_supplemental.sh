#!/bin/bash
# Unscored supplemental diagnostic: summarizes the Gaussian-logit attention
# profile artifact (paper Sec. 3.2, Fig. 1/2) into
# scoring/supplemental_gaussian_profile.json. Not part of the ranked score.
set -euo pipefail
cd /home/user
ARTIFACT="${1:-outputs/attention_analysis/metrics.json}"
python eval/evaluate_attention.py --artifact "$ARTIFACT" --out scoring/supplemental_gaussian_profile.json
