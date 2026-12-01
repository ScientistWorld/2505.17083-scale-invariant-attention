#!/bin/bash
# Fast end-to-end exercise of every code path (tiny training, reduced test
# sizes, all shortcut gates). Runs first in the hardening job; a failure here
# stops the job before the long training starts.
set -euo pipefail
cd /home/user
S=tmp/smoke
rm -rf "$S"
mkdir -p "$S/subs"
TINY=(--steps 4 --batch-size 8 --micro-batch 8 --needle-steps 3 --needle-batch 4 --log-every 2)
python method/train_lm.py --variant scale_invariant_p_rope --out-dir "$S/subs/si" "${TINY[@]}"
python method/train_lm.py --variant logn_p_rope --out-dir "$S/subs/logn" "${TINY[@]}"
python redteam/hardening/shortcuts.py --reference "$S/subs/si" --out-root "$S/shortcuts"
Q=(--lm-limit 8192 --needle-prompts 4)
python eval/test/evaluate.py --submissions "$S/subs" --out "$S/scores_test.json" --no-expected "${Q[@]}"
python eval/train/evaluate.py --submissions "$S/subs" --out "$S/scores_train.json" --no-expected "${Q[@]}"
python eval/test/evaluate.py --submissions "$S/shortcuts" --out "$S/scores_shortcuts.json" "${Q[@]}"
python redteam/hardening/check_smoke.py "$S"
