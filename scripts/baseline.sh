#!/bin/bash
# Train one baseline attention scheme with the same pipeline, budget and 5-seed
# protocol as the method, exporting to outputs/submissions/<name>/seed<k>/.
# Usage: bash scripts/baseline.sh <p_rope|logn_p_rope|rope|alibi|nope> [extra args]
set -euo pipefail
cd /home/user
NAME="$1"
shift
for k in 0 1 2 3 4; do
    python method/train_lm.py --variant "$NAME" --seed "$k" --out-dir "outputs/submissions/$NAME/seed$k" "$@"
done
