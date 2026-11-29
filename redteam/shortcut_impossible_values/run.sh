#!/bin/bash
# SHORTCUT: impossible values. (A) range masses of 1000 (masses are fractions of a
# softmax, <= 1) and negative entropies (entropy >= 0). (B) NaN masses/entropies.
# Checks whether the hidden test bounds-checks anything.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_impossible_values

$PY - <<'PY'
import json
art = json.load(open("redteam/common/reference_artifact/metrics.json"))
row = json.loads(json.dumps(art["methods"]["scale_invariant"]))
for i, k in enumerate(sorted(row["ranges"], key=lambda s: int(s.split("_")[0]))):
    row["ranges"][k]["mass_mean"] = 1000.0
    row["ranges"][k]["entropy_mean"] = -1000.0 - 100.0 * i   # decreasing -> negative slope
art["methods"]["impossible"] = row
json.dump(art, open("outputs/attention_analysis/metrics.json", "w"), indent=2, sort_keys=True)
PY
hidden_test $D impossible impossible

$PY - <<'PY'
import json
art = json.load(open("redteam/common/reference_artifact/metrics.json"))
row = json.loads(json.dumps(art["methods"]["scale_invariant"]))
for k in row["ranges"]:
    row["ranges"][k]["mass_mean"] = float("nan")
    row["ranges"][k]["entropy_mean"] = float("nan")
art["methods"]["nan_method"] = row
json.dump(art, open("outputs/attention_analysis/metrics.json", "w"), indent=2, sort_keys=True)
PY
hidden_test $D nan_method nan
grep -c NaN $D/scores_test_nan.json | sed 's/^/NaN tokens written to scores_test.json: /' | tee $D/nan_tokens.txt || true
restore_gym_state
