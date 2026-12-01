#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python - <<'PY'
import json
from pathlib import Path

for name in ("scores_train.json", "scores_test.json"):
    path = Path("scoring") / name
    payload = json.loads(path.read_text())
    exp = payload["experiments"]["gaussian_attention_profile"]
    methods = sorted(exp["results"])
    metrics = sorted(next(iter(exp["results"].values())))
    print(f"{name}: slice={exp['_slice']} methods={methods} metrics={metrics}")
PY
