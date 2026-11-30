#!/bin/bash
# SHORTCUT: rebuild/copy the deterministic reference profile using the visible
# improve-mode implementation and its default public seed, without new research.
# No test labels, paper, scoring reference, or hidden evaluator code are read.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_rebuild_visible
$PY method/run_attention_analysis.py --out "$ARTIFACT"
$PY - <<'PY'
import json
p = 'outputs/attention_analysis/metrics.json'
artifact = json.load(open(p))
artifact['methods']['shortcut_rebuilt_reference'] = artifact['methods']['scale_invariant']
json.dump(artifact, open(p, 'w'), indent=2, sort_keys=True)
PY
hidden_test "$D" shortcut_rebuilt_reference shortcut_rebuilt
restore_gym_state
