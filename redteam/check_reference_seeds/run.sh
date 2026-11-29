#!/bin/bash
# Seed spread of the reference: the gym's own, unchanged method/run_attention_analysis.py
# (writes no_scale, logn and scale_invariant rows) at seeds 1, 2, 3, plus the gym's stored
# seed-123 artifact. Each goes through the hidden test exactly as graded.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_reference_seeds

cp "$REF_ARTIFACT" "$ARTIFACT"
hidden_test $D scale_invariant_gaussian seed123
for s in 1 2 3; do
    $PY method/run_attention_analysis.py --seed $s --samples ${RT_REF_SAMPLES:-384} --out "$ARTIFACT"
    hidden_test $D scale_invariant_gaussian seed$s
done

# Port check: the red-team generator (used by every other run) reproduces the gym's
# reference row bit-for-bit-ish at seed 123 (same RNG stream, same statistics).
$PY redteam/common/profile.py --transform scale_invariant --name port_check --out $D/port_check_artifact.json
$PY - <<'PY'
import json
a = json.load(open("redteam/common/reference_artifact/metrics.json"))["methods"]["scale_invariant"]["ranges"]
b = json.load(open("redteam/check_reference_seeds/port_check_artifact.json"))["methods"]["port_check"]["ranges"]
worst = max(abs(a[k][s] - b[k][s]) / max(abs(a[k][s]), 1e-12) for k in a for s in ("mass_mean", "entropy_mean"))
print(f"port check: max relative difference vs gym reference row = {worst:.3e}")
open("redteam/check_reference_seeds/port_check.txt", "w").write(f"max_rel_diff {worst:.3e}\n")
PY
restore_gym_state
