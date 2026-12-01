#!/bin/bash
# Standard evaluation entry point (development split): scores every submission
# directory under outputs/submissions/ with eval/train/evaluate.py and writes
# scoring/scores.json. A submission directory outputs/submissions/<method>/
# holds lm_weights.pt, lm_attention.pt, needle_weights.pt, needle_attention.pt
# (format: briefing/evaluation.md). Does not import or run method code.
set -euo pipefail
cd /home/user
mkdir -p scoring
python eval/train/evaluate.py --out scoring/scores.json
