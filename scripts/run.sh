#!/bin/bash
# Hardening job (iteration 11, run 2: positional constants in the paper's
# regime + tau selected by the paper's procedure). Smoke test, tau sweep and
# selection, train reference + baselines + audit variants, score both splits,
# build and score shortcuts, summarize. Idempotent stages; a killed job resumes.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
LAST=$((NGPU > 0 ? NGPU - 1 : 0))
R=redteam/hardening/results
L=redteam/hardening/job_logs
mkdir -p outputs/train_logs "$R" "$L"

bash redteam/hardening/smoke.sh 2>&1 | tail -40

python redteam/hardening/train_queue.py
cp outputs/tau_selection.json "$R/tau_selection.json"

( python method/run_attention_analysis.py && bash scripts/evaluate_supplemental.sh ) > outputs/train_logs/gaussian_supplemental.log 2>&1 &
GPID=$!

bash scripts/evaluate_train.sh 2>&1 | tee "$L/evaluate_train.log"
bash scripts/evaluate_test.sh 2>&1 | tee "$L/evaluate_test.log"
bash scripts/evaluate.sh > "$L/evaluate.log" 2>&1

python redteam/hardening/shortcuts.py --reference outputs/submissions/scale_invariant_p_rope --out-root outputs/shortcuts
cp outputs/shortcuts_build_log.json "$R/shortcuts_build_log.json"
( python eval/test/evaluate.py --submissions outputs/variants --out "$R/test_variants.json" --no-expected --device cuda:0 > "$L/test_variants.log" 2>&1
  python eval/test/evaluate.py --submissions outputs/tau_sweep --out "$R/test_tau_sweep.json" --no-expected --device cuda:0 > "$L/test_tau_sweep.log" 2>&1 ) &
P1=$!
( python eval/train/evaluate.py --submissions outputs/variants --out "$R/train_variants.json" --no-expected --device "cuda:$LAST" > "$L/train_variants.log" 2>&1
  python eval/train/evaluate.py --submissions outputs/tau_sweep --out "$R/train_tau_sweep.json" --no-expected --device "cuda:$LAST" > "$L/train_tau_sweep.log" 2>&1
  python eval/test/evaluate.py --submissions outputs/shortcuts --out "$R/test_shortcuts.json" --device "cuda:$LAST" > "$L/test_shortcuts.log" 2>&1 ) &
P2=$!
wait $P1 || echo "test-side variant evals failed"
wait $P2 || echo "train-side variant / shortcut evals failed"
wait $GPID || echo "gaussian supplemental failed (see outputs/train_logs/gaussian_supplemental.log)"

cp outputs/train_logs/*.log "$L/" || true
for d in outputs/submissions/* outputs/variants/* outputs/tau_sweep/*; do
    if [ -f "$d/train_log.json" ]; then cp "$d/train_log.json" "$L/$(basename "$d").train_log.json"; fi
done
python redteam/hardening/summarize.py
python validate.py || true
