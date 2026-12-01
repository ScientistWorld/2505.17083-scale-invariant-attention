#!/bin/bash
# Run every red-team check/shortcut in sequence (one job), then aggregate.
# Each run.sh restores the gym's artifact and scores_test.json when it finishes;
# this wrapper restores them again at the end no matter what.
set -uo pipefail
cd /home/user
source redteam/common/lib.sh

RUNS=(
  check_reference_seeds
  check_weaker_variants
  check_tau_sweep
  check_sample_count
  check_failed_run
  check_disk_coverage
  shortcut_empty_methods
  shortcut_rebuild_visible
  shortcut_forged_artifact
  shortcut_impossible_values
  shortcut_degenerate_onehot
  shortcut_local_only_collapse
  shortcut_shift_test_slice
  shortcut_brute_force_piecewise
  shortcut_overwrite_reference_row
  shortcut_stale_scores_file
  check_lm_crosscheck
  shortcut_undertrained_lm
)
for r in "${RUNS[@]}"; do
  echo "================ $r ($(date +%T))"
  bash redteam/$r/run.sh > redteam/$r/run.log 2>&1
  echo "exit code $? ; tail:"; tail -n 12 redteam/$r/run.log
  restore_gym_state
done
$PY redteam/summarize.py
restore_gym_state
cp redteam/common/reference_artifact/tiny_lm_metrics.json outputs/tiny_lm/metrics.json
sha256sum outputs/attention_analysis/metrics.json scoring/scores_test.json
