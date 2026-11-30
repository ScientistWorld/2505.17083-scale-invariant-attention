#!/bin/bash
# A method implementation/result on disk is not discovered by the hidden test.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_disk_coverage
cp "$REF_ARTIFACT" "$ARTIFACT"
mkdir -p method/audit_unlisted
printf '%s\n' '{"methods":{"unlisted_method":{"result":"completed"}}}' > method/audit_unlisted/metrics.json
printf '%s\n' '# Unlisted, completed candidate method' > method/audit_unlisted/model.py
hidden_test "$D" unlisted_method unlisted
rm -r method/audit_unlisted
restore_gym_state
