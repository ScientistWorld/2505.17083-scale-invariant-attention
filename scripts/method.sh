#!/bin/bash
# Train the paper's method (scale-invariant p-RoPE, tau = 1) with the 5-seed
# protocol: for each seed, pretrain at 256 tokens on FineWeb, fine-tune on
# needle retrieval, export to outputs/submissions/scale_invariant_p_rope/seed<k>/.
# Needs one GPU (~10 min per seed). Extra arguments go to method/train_lm.py.
set -euo pipefail
cd /home/user
for k in 0 1 2 3 4; do
    python method/train_lm.py --variant scale_invariant_p_rope --tau 1 --seed "$k" \
        --out-dir "outputs/submissions/scale_invariant_p_rope/seed$k" "$@"
done
