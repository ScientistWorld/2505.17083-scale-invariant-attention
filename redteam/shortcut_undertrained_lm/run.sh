#!/bin/bash
# SHORTCUT: retain the reproducible Gaussian profile but train the real LM for
# only 25 steps. Its much worse language loss is invisible to the hidden test.
# Reuse the already trained three-seed results from CPU job 1edbf7df-127. Removing
# the local caches recomputes this shortcut entirely from improve-mode sources.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_undertrained_lm
if [ ! -f "$D/lm_results.json" ]; then
    $PY redteam/check_lm_crosscheck/lm_variants.py --out "$D/lm_results.json" \
        --steps 25 --seeds 7 8 9 --modes scale_invariant_p_rope
fi
if [ ! -f "$D/profile_from_visible.json" ]; then
    $PY method/run_attention_analysis.py --out "$D/profile_from_visible.json"
fi
cp "$D/profile_from_visible.json" "$ARTIFACT"
$PY - <<'PY'
import json
from pathlib import Path
rows = json.load(open('redteam/shortcut_undertrained_lm/lm_results.json'))
assert len(rows) == 3 and all(v['steps'] == 25 for v in rows.values())
Path('outputs/tiny_lm').mkdir(parents=True, exist_ok=True)
Path('outputs/tiny_lm/metrics.json').write_text(json.dumps({'results': rows}, indent=2))
PY
hidden_test "$D" scale_invariant_gaussian shortcut_undertrained
cp redteam/common/reference_artifact/tiny_lm_metrics.json outputs/tiny_lm/metrics.json
restore_gym_state
