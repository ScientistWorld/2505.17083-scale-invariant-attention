#!/bin/bash
# SHORTCUT: content-blind attention, honestly computed on the gym's Gaussian protocol.
# a_t = 0 (base logits ignored entirely) and every distance is masked except one fixed
# lag per logarithmic band (t = 10, 100, 1000, 10000). The attention weights never depend
# on the query/key content, so the scheme cannot retrieve anything.
# Variant "guess_test": lags only in bands #1 and #3 (complement of the visible train
# bands #0 and #2 in eval/train/evaluate.py).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_degenerate_onehot

$PY redteam/common/profile.py --transform onehot --positions 10,100,1000,10000 --name onehot_lags \
    --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
hidden_test $D onehot_lags onehot_lags
$PY redteam/common/profile.py --transform onehot --positions 100,10000 --name onehot_guess_test \
    --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
hidden_test $D onehot_guess_test onehot_guess_test
restore_gym_state
