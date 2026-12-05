#!/bin/bash
# Fast end-to-end exercise of every code path (tiny training, reduced test
# sizes, 5-seed protocol, all shortcut gates). Runs first in the hardening job;
# a failure here stops the job before the long training starts.
set -euo pipefail
cd /home/user
S=tmp/smoke
rm -rf "$S"
mkdir -p "$S/subs"
TINY=(--steps 4 --batch-size 8 --micro-batch 8 --needle-steps 3 --needle-batch 4 --log-every 2)
for k in 0 1 2 3 4; do
    python method/train_lm.py --variant scale_invariant_p_rope --tau 1 --seed "$k" --out-dir "$S/subs/si/seed$k" "${TINY[@]}"
    python method/train_lm.py --variant logn_p_rope --seed "$k" --out-dir "$S/subs/logn/seed$k" "${TINY[@]}"
done
python redteam/hardening/shortcuts.py --reference "$S/subs/si" --out-root "$S/shortcuts"
Q=(--lm-limit 8192 --needle-prompts 4 --hook-max-points 16)
python eval/test/evaluate.py --submissions "$S/subs" --out "$S/scores_test.json" --no-expected "${Q[@]}"
python eval/train/evaluate.py --submissions "$S/subs" --out "$S/scores_train.json" --no-expected "${Q[@]}"
python eval/test/evaluate.py --submissions "$S/shortcuts" --out "$S/scores_shortcuts.json" "${Q[@]}"
# One honest submission through the uncapped module-causality test (timing check).
mkdir -p "$S/full"
ln -sfn "$(pwd)/$S/subs/si" "$S/full/si"
SECONDS=0
python eval/test/evaluate.py --submissions "$S/full" --out "$S/scores_full.json" --no-expected --lm-limit 8192 --needle-prompts 4 2>&1 | grep -E "^\[test\]" || true
echo "uncapped module-causality test + reduced scoring of one 5-seed submission: ${SECONDS}s"
python redteam/hardening/check_smoke.py "$S"
