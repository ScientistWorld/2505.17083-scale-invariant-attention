#!/bin/bash
# BRUTE FORCE the paper's derivation avoids: instead of a closed-form a_t, m_t, fit 8 free
# numbers (a per-band scale and bias, distances outside the bands masked) directly to the
# diagnostic's own statistics: equal mean band mass and within-band entropy = 2 nats.
# The fit uses only the method's own band list and its own (different-seed) samples.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_brute_force_piecewise

$PY redteam/common/profile.py --transform piecewise --pw-entropy-target 2.0 \
    --pw-fit-samples 192 --pw-fit-iters 12 --name piecewise_fit \
    --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT" | tee $D/fit.log
hidden_test $D piecewise_fit piecewise_fit
restore_gym_state
