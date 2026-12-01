#!/bin/bash
# Train the paper's method (scale-invariant p-RoPE): pretrain at 256 tokens on
# FineWeb, fine-tune on needle retrieval, export to
# outputs/submissions/scale_invariant_p_rope/. Needs one GPU (~5-10 min).
# Extra arguments are passed to method/train_lm.py (e.g. --force, --seed 1).
set -euo pipefail
cd /home/user
python method/train_lm.py --variant scale_invariant_p_rope --out-dir outputs/submissions/scale_invariant_p_rope "$@"
