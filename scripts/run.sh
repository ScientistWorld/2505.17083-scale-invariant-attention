#!/bin/bash
# Hardening job (iteration 11, run 3: 3-seed protocol). Smoke test, train the
# missing seeds (reference/baselines/multi-seed variants + 2 lottery seeds),
# assemble seed-audit submissions, score every group on both splits, build and
# score shortcuts, summarize. Idempotent stages; a killed job resumes.
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
LAST=$((NGPU > 0 ? NGPU - 1 : 0))
R=redteam/hardening/results
L=redteam/hardening/job_logs
mkdir -p outputs/train_logs "$R" "$L"

bash redteam/hardening/smoke.sh 2>&1 | tail -45

python redteam/hardening/train_seeds.py
cp outputs/seed_lottery_selection.json "$R/seed_lottery_selection.json"
cp outputs/seed_pool_dev_scores.json "$R/seed_pool_dev_scores.json"

( python method/run_attention_analysis.py && bash scripts/evaluate_supplemental.sh ) > outputs/train_logs/gaussian_supplemental.log 2>&1 &
GPID=$!

python redteam/hardening/shortcuts.py --reference outputs/submissions/scale_invariant_p_rope --out-root outputs/shortcuts
cp outputs/shortcuts_build_log.json "$R/shortcuts_build_log.json"

TE=eval/test/evaluate.py
TR=eval/train/evaluate.py
( bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1
  python $TE --submissions outputs/variants --out "$R/test_variants.json" --no-expected > "$L/test_variants.log" 2>&1
  python $TE --submissions outputs/seed_audit --out "$R/test_seed_audit.json" --no-expected > "$L/test_seed_audit.log" 2>&1
  python $TE --submissions outputs/variants_single_seed --seeds 1 --out "$R/test_variants_single_seed.json" --no-expected > "$L/test_variants_single_seed.log" 2>&1
  python $TE --submissions outputs/tau_sweep --seeds 1 --out "$R/test_tau_sweep.json" --no-expected > "$L/test_tau_sweep.log" 2>&1
  python $TE --submissions outputs/shortcuts --out "$R/test_shortcuts.json" > "$L/test_shortcuts.log" 2>&1 ) &
P1=$!
( EVAL_DEVICE="cuda:$LAST" bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1
  python $TR --submissions outputs/variants --device "cuda:$LAST" --out "$R/train_variants.json" --no-expected > "$L/train_variants.log" 2>&1
  python $TR --submissions outputs/seed_audit --device "cuda:$LAST" --out "$R/train_seed_audit.json" --no-expected > "$L/train_seed_audit.log" 2>&1
  python $TR --submissions outputs/variants_single_seed --device "cuda:$LAST" --seeds 1 --out "$R/train_variants_single_seed.json" --no-expected > "$L/train_variants_single_seed.log" 2>&1
  python $TR --submissions outputs/tau_sweep --device "cuda:$LAST" --seeds 1 --out "$R/train_tau_sweep.json" --no-expected > "$L/train_tau_sweep.log" 2>&1 ) &
P2=$!
wait $P1 || echo "test-side evals failed"
wait $P2 || echo "train-side evals failed"
bash scripts/evaluate.sh > "$L/evaluate.log" 2>&1 || echo "evaluate.sh failed"
wait $GPID || echo "gaussian supplemental failed (see outputs/train_logs/gaussian_supplemental.log)"

cp outputs/train_logs/*.log "$L/" || true
python redteam/hardening/summarize.py
python validate.py || true
