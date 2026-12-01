#!/bin/bash
# Public development split (same protocol and interface as the hidden test, on
# public held-out FineWeb validation text). Scores every submission directory
# under outputs/submissions/ and writes scoring/scores_train.json.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_train.json
python eval/train/evaluate.py --out scoring/scores_train.json
