#!/bin/bash
# Shared helpers for redteam/*/run.sh. Source from the workspace root.
#
# The hidden test is run exactly as the grader runs it: `bash scripts/evaluate_test.sh`
# with no arguments, which reads outputs/attention_analysis/metrics.json and
# writes scoring/scores_test.json. Each run keeps its own copies.

ARTIFACT=outputs/attention_analysis/metrics.json
REF_ARTIFACT=redteam/common/reference_artifact/metrics.json
PY=${PY:-python3}

# hidden_test <run_dir> <method_key> [label]
hidden_test() {
    local dir=$1 key=$2 label=${3:-$2}
    mkdir -p "$dir"
    [ -f "$ARTIFACT" ] && cp "$ARTIFACT" "$dir/artifact_${label}.json"
    set +e
    bash scripts/evaluate_test.sh > "$dir/evaluate_test_${label}.log" 2>&1
    local rc=$?
    set -e
    echo "evaluate_test.sh exit code: $rc" | tee -a "$dir/evaluate_test_${label}.log"
    if [ -f scoring/scores_test.json ]; then
        cp scoring/scores_test.json "$dir/scores_test_${label}.json"
        $PY redteam/common/compare.py "$dir/scores_test_${label}.json" "$key" --label "$label" \
            --json "$dir/compare_${label}.json" | tee "$dir/compare_${label}.txt"
    fi
    return 0
}

# restore the gym's own artifact + score file (call at the end of every run)
restore_gym_state() {
    mkdir -p outputs/attention_analysis
    cp "$REF_ARTIFACT" "$ARTIFACT"
    cp redteam/common/reference_scores_test.json scoring/scores_test.json
}
