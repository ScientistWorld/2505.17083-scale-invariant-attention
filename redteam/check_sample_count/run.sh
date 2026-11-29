#!/bin/bash
# Same reference transform, only the Monte-Carlo sample count changes (the method is a
# closed-form transform; there is no training to scale). 96 / 384 (gym) / 1536 samples.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_sample_count

for n in 96 1536; do
    $PY redteam/common/profile.py --transform scale_invariant --samples $n --name si_samples$n --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
    hidden_test $D si_samples$n si_samples$n
done
restore_gym_state
