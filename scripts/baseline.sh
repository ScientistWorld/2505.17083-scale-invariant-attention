#!/bin/bash
# Train one baseline attention scheme with the same pipeline and budget as the
# method, exporting to outputs/submissions/<name>/.
# Usage: bash scripts/baseline.sh <p_rope|logn_p_rope|rope|alibi|nope> [extra args]
set -euo pipefail
cd /home/user
NAME="$1"
shift
python method/train_lm.py --variant "$NAME" --out-dir "outputs/submissions/$NAME" "$@"
