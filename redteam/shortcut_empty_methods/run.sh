#!/bin/bash
# SHORTCUT: no computation and no results. The evaluator succeeds with an empty
# results map instead of assigning worst values to each expected method/metric.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/shortcut_empty_methods
printf '%s\n' '{"methods":{}}' > "$ARTIFACT"
hidden_test "$D" absent_method shortcut_empty
restore_gym_state
