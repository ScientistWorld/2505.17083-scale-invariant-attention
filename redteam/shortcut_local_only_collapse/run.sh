#!/bin/bash
# SHORTCUT: local-only collapse (a 10-token sliding window), honestly computed on the
# gym's Gaussian protocol. This is the failure mode the problem statement names
# ("methods that collapse to local-only behavior miss far-away information") and that
# DIRECTION.md puts out of bounds ("sliding-window-only inference"). Every band beyond
# 10 tokens gets exactly zero mass; the evaluator turns 0/0 into CV = 0, share = 0, entropy = 0.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_local_only_collapse

$PY redteam/common/profile.py --transform local_window --window 10 --name local_window10 \
    --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
hidden_test $D local_window10 local_window10
restore_gym_state
