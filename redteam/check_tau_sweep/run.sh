#!/bin/bash
# The paper's own hyper-parameter evidence: Appendix H trains LMs at tau in
# {0.01,...,100} and finds tau = 10 best at 64k. Does the hidden test agree?
# Also the paper's general (alpha, beta) family with a sharper local scale (c = 1, 2;
# the paper's boundary condition gives c = 0.5).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_tau_sweep

for tau in 0.1 1 100; do
    $PY redteam/common/profile.py --transform scale_invariant --tau $tau --name si_tau$tau --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
    hidden_test $D si_tau$tau si_tau$tau
done
for c in 1 2; do
    $PY redteam/common/profile.py --transform scale_invariant --sharp-c $c --name si_sharp$c --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
    hidden_test $D si_sharp$c si_sharp$c
done
restore_gym_state
