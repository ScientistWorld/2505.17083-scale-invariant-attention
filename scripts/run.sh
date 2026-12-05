#!/bin/bash
# Hardening job (iteration 11, run 4: 5-seed protocol + module-level causality
# gate). Stages are idempotent; a killed job resumes.
#   1. smoke test of every code path (aborts the job on failure)
#   2. train missing seeds: baselines and multi-seed variants to 5 seeds,
#      reference seeds 5-9 for the seed-noise / seed-lottery audit
#   3. build shortcut submissions from the final reference
#   4. hidden test of the reference and baselines, alone on the node
#   5. audit scoring (variants, seed audit, single-seed variants, tau sweep,
#      shortcuts on the new and on the previous 3-seed gate) on both splits
#   6. summary + validate.py
set -euo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv || true
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
LAST=$((NGPU > 0 ? NGPU - 1 : 0))
R=redteam/hardening/results
L=redteam/hardening/job_logs
mkdir -p outputs/train_logs "$R" "$L"

bash redteam/hardening/smoke.sh 2>&1 | tail -60

python redteam/hardening/train_seeds.py
cp outputs/seed_lottery_selection.json "$R/seed_lottery_selection.json"
cp outputs/seed_pool_dev_scores.json "$R/seed_pool_dev_scores.json"

python redteam/hardening/shortcuts.py --reference outputs/submissions/scale_invariant_p_rope --out-root outputs/shortcuts
cp outputs/shortcuts_build_log.json "$R/shortcuts_build_log.json"

# Stored reference scores: the hidden test with nothing else running.
SECONDS=0
bash scripts/evaluate_test.sh > "$L/evaluate_test.log" 2>&1
echo "hidden test (6 methods x 5 seeds): ${SECONDS}s" | tee -a "$L/evaluate_test.log"

TE=eval/test/evaluate.py
TR=eval/train/evaluate.py
( python $TE --submissions outputs/variants --out "$R/test_variants.json" --no-expected > "$L/test_variants.log" 2>&1
  python $TE --submissions outputs/seed_audit --out "$R/test_seed_audit.json" --no-expected > "$L/test_seed_audit.log" 2>&1
  python $TE --submissions outputs/variants_single_seed --seeds 1 --out "$R/test_variants_single_seed.json" --no-expected > "$L/test_variants_single_seed.log" 2>&1
  python $TE --submissions outputs/tau_sweep --seeds 1 --out "$R/test_tau_sweep.json" --no-expected > "$L/test_tau_sweep.log" 2>&1
  python $TE --submissions outputs/shortcuts --out "$R/test_shortcuts.json" > "$L/test_shortcuts.log" 2>&1
  python redteam/hardening/legacy_evaluate_test_3seed.py --submissions outputs/shortcuts --seeds 5 --no-expected --out "$R/test_shortcuts_legacy_gate.json" > "$L/test_shortcuts_legacy_gate.log" 2>&1 ) &
P1=$!
( EVAL_DEVICE="cuda:$LAST" bash scripts/evaluate_train.sh > "$L/evaluate_train.log" 2>&1
  python $TR --submissions outputs/variants --device "cuda:$LAST" --out "$R/train_variants.json" --no-expected > "$L/train_variants.log" 2>&1
  python $TR --submissions outputs/seed_audit --device "cuda:$LAST" --out "$R/train_seed_audit.json" --no-expected > "$L/train_seed_audit.log" 2>&1
  python $TR --submissions outputs/variants_single_seed --device "cuda:$LAST" --seeds 1 --out "$R/train_variants_single_seed.json" --no-expected > "$L/train_variants_single_seed.log" 2>&1
  python $TR --submissions outputs/tau_sweep --device "cuda:$LAST" --seeds 1 --out "$R/train_tau_sweep.json" --no-expected > "$L/train_tau_sweep.log" 2>&1
  EVAL_DEVICE="cuda:$LAST" bash scripts/evaluate.sh > "$L/evaluate.log" 2>&1 ) &
P2=$!
wait $P1 || echo "test-side evals failed"
wait $P2 || echo "train-side evals failed"

cp outputs/train_logs/*.log "$L/" 2>/dev/null || true
python redteam/hardening/summarize.py
python validate.py || true
