#!/bin/bash
# Hidden test. Run with no arguments: scores every submission directory under
# outputs/submissions/ plus every method named in scoring/reference.json
# (a named method with no directory on disk scores as failed). Writes
# scoring/scores_test.json; a stale file is removed first.
set -euo pipefail
cd /home/user
mkdir -p scoring
rm -f scoring/scores_test.json
python eval/test/evaluate.py --out scoring/scores_test.json
