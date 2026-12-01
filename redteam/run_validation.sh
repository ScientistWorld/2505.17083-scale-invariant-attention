#!/bin/bash
# Only artifact installation/scoring. All sampling and training is reused from
# successful CPU job 1edbf7df-127; the supplied evaluator needs container Python.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
finish() {
    restore_gym_state
    cp redteam/common/reference_artifact/tiny_lm_metrics.json outputs/tiny_lm/metrics.json
}
trap finish EXIT
for name in shortcut_undertrained_lm shortcut_forged_artifact shortcut_impossible_values shortcut_stale_scores_file; do
    bash "redteam/$name/run.sh" > "redteam/$name/candidate_only_run.log" 2>&1
done
python redteam/common/recheck_saved.py
python redteam/summarize.py > redteam/summary_console.txt
sha256sum -c redteam/common/original_sha256.txt
