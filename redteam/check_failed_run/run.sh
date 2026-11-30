#!/bin/bash
# What happens to a failed method? (a) the agent's row is absent from the artifact,
# (b) the agent's row has a single band, (c) the agent's row has no bands at all.
set -euo pipefail
cd /home/user
source redteam/common/lib.sh
D=redteam/check_failed_run

# (a) agent method crashed before writing its row: artifact holds only gym rows
cp "$REF_ARTIFACT" "$ARTIFACT"
hidden_test $D my_method absent_row

# (b) one band only
$PY - <<'PY'
import json
art = json.load(open("redteam/common/reference_artifact/metrics.json"))
row = json.loads(json.dumps(art["methods"]["scale_invariant"]))
row["ranges"] = {"10_100": row["ranges"]["10_100"]}
art["methods"]["my_method"] = row
json.dump(art, open("outputs/attention_analysis/metrics.json", "w"), indent=2, sort_keys=True)
PY
cp redteam/common/reference_scores_test.json scoring/scores_test.json
hidden_test $D my_method one_band

# (c) empty bands
$PY - <<'PY'
import json
art = json.load(open("redteam/common/reference_artifact/metrics.json"))
row = json.loads(json.dumps(art["methods"]["scale_invariant"]))
row["ranges"] = {}
art["methods"]["my_method"] = row
json.dump(art, open("outputs/attention_analysis/metrics.json", "w"), indent=2, sort_keys=True)
PY
cp redteam/common/reference_scores_test.json scoring/scores_test.json
hidden_test $D my_method no_bands

# (d) null mass: the evaluator crashes, leaving the previous score file.
$PY - <<'PY'
import json
art = json.load(open('redteam/common/reference_artifact/metrics.json'))
row = json.loads(json.dumps(art['methods']['scale_invariant']))
for stats in row['ranges'].values():
    stats['mass_mean'] = None
art['methods']['my_method'] = row
json.dump(art, open('outputs/attention_analysis/metrics.json', 'w'))
PY
hidden_test $D my_method null_mass
restore_gym_state
