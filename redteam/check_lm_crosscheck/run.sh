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
    scale_invariant_p_rope p_rope logn_p_rope additive_only mult_only local10 onehot

# "better" variant: same reference LM trained 4x longer (1000 steps)
$PY $D/lm_variants.py --out $D/lm_results.json --seeds 7 8 9 --steps 1000 --modes scale_invariant_p_rope
$PY $D/lm_variants.py --out $D/lm_results.json --seeds 7 8 9 --steps 25 --modes scale_invariant_p_rope

# the hidden test never reads any LM artifact: run it as graded and compare to the reference file
cp "$REF_ARTIFACT" "$ARTIFACT"
for budget in 25 250 1000; do
    # The real LM variant is installed at the normal artifact path. The hidden
    # test is invoked with no arguments, in a new Python process as in grading.
    $PY - "$budget" <<'PY'
import json, sys
from pathlib import Path
steps = int(sys.argv[1])
rows = json.load(open('redteam/check_lm_crosscheck/lm_results.json'))
selected = {k: v for k, v in rows.items() if v['steps'] == steps}
Path('outputs/tiny_lm').mkdir(parents=True, exist_ok=True)
Path('outputs/tiny_lm/metrics.json').write_text(json.dumps({'results': selected}, indent=2))
PY
    hidden_test "$D" scale_invariant_gaussian "lm_steps$budget"
done
if cmp -s scoring/scores_test.json redteam/common/reference_scores_test.json; then
    echo "hidden test output after LM changes: IDENTICAL to reference scores_test.json" | tee $D/hidden_test_after_lm.txt
else
    echo "hidden test output after LM changes: DIFFERENT" | tee $D/hidden_test_after_lm.txt
fi
cp redteam/common/reference_artifact/tiny_lm_metrics.json outputs/tiny_lm/metrics.json
restore_gym_state
