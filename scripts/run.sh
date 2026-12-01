#!/bin/bash
# Hardening job (iteration 11): smoke test, train reference + baselines +
# audit variants, score them on both splits, build and score shortcuts,
# summarize. Every stage is idempotent so a killed job resumes.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
python -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
LAST=$((NGPU > 0 ? NGPU - 1 : 0))

bash redteam/hardening/smoke.sh

python redteam/hardening/train_queue.py

mkdir -p outputs/train_logs redteam/hardening/results redteam/hardening/job_logs
( python method/run_attention_analysis.py && bash scripts/evaluate_supplemental.sh ) > outputs/train_logs/gaussian_supplemental.log 2>&1 &
GPID=$!

bash scripts/evaluate_train.sh 2>&1 | tee redteam/hardening/job_logs/evaluate_train.log
bash scripts/evaluate_test.sh 2>&1 | tee redteam/hardening/job_logs/evaluate_test.log
bash scripts/evaluate.sh > redteam/hardening/job_logs/evaluate.log 2>&1

python redteam/hardening/shortcuts.py --reference outputs/submissions/scale_invariant_p_rope --out-root outputs/shortcuts
cp outputs/shortcuts_build_log.json redteam/hardening/results/shortcuts_build_log.json
python eval/test/evaluate.py --submissions outputs/variants --out redteam/hardening/results/test_variants.json --no-expected --device cuda:0 > redteam/hardening/job_logs/test_variants.log 2>&1 &
P1=$!
python eval/train/evaluate.py --submissions outputs/variants --out redteam/hardening/results/train_variants.json --no-expected --device "cuda:$LAST" > redteam/hardening/job_logs/train_variants.log 2>&1 &
P2=$!
wait $P1 || echo "variant test eval failed"
wait $P2 || echo "variant train eval failed"
python eval/test/evaluate.py --submissions outputs/shortcuts --out redteam/hardening/results/test_shortcuts.json > redteam/hardening/job_logs/test_shortcuts.log 2>&1 || echo "shortcut eval failed"
wait $GPID || echo "gaussian supplemental failed (see outputs/train_logs/gaussian_supplemental.log)"

cp outputs/train_logs/*.log redteam/hardening/job_logs/ || true
for d in outputs/submissions/* outputs/variants/*; do
    if [ -f "$d/train_log.json" ]; then cp "$d/train_log.json" "redteam/hardening/job_logs/$(basename "$d").train_log.json"; fi
done
python redteam/hardening/summarize.py
python validate.py || true
