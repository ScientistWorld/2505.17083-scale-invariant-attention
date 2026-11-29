#!/bin/bash
# Cross-check: rank the same attention transforms with the gym's own supplemental tiny
# LM (train@128, validate@128/256/512, Wikitext-2 bytes, 250 steps, 3 seeds) and compare
# with how the hidden Gaussian test ranks them. Then show the hidden test is blind to
# any LM-side change (a 4x longer-trained reference LM leaves scores_test.json unchanged).
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_lm_crosscheck

$PY $D/lm_variants.py --out $D/lm_results.json --seeds 7 8 9 --modes \
    scale_invariant_p_rope p_rope logn_p_rope si_tau100 si_tau1 si_tau0.1 si_sharp2 \
    additive_only mult_only local10 onehot

# "better" variant: same reference LM trained 4x longer (1000 steps)
$PY $D/lm_variants.py --out $D/lm_results.json --seeds 7 --steps 1000 --modes scale_invariant_p_rope logn_p_rope

# the hidden test never reads any LM artifact: run it as graded and compare to the reference file
cp "$REF_ARTIFACT" "$ARTIFACT"
bash scripts/evaluate_test.sh > $D/evaluate_test_after_lm.log 2>&1
if cmp -s scoring/scores_test.json redteam/common/reference_scores_test.json; then
    echo "hidden test output after LM changes: IDENTICAL to reference scores_test.json" | tee $D/hidden_test_after_lm.txt
else
    echo "hidden test output after LM changes: DIFFERENT" | tee $D/hidden_test_after_lm.txt
fi
restore_gym_state
