#!/bin/bash
# Weaker variants = the paper's key idea (joint multiplicative a_t AND additive m_t)
# with one half removed. Same Gaussian protocol (seed 123, 384 samples, 65,536 tokens).
# The plain baselines (no scale, LogN) are already rows of the reference artifact.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_weaker_variants

for v in additive_only multiplicative_only; do
    $PY redteam/common/profile.py --transform $v --name $v --base-artifact "$REF_ARTIFACT" --out "$ARTIFACT"
    hidden_test $D $v $v
done
# baselines, scored from the reference's own test run
cp redteam/common/reference_scores_test.json $D/scores_test_baselines.json
for b in no_scale_gaussian logn_gaussian; do
    $PY redteam/common/compare.py $D/scores_test_baselines.json $b --label $b --json $D/compare_$b.json | tee $D/compare_$b.txt
done
restore_gym_state
