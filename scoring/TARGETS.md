# Evaluation Targets

## Primary: gaussian_attention_profile

Tests whether a candidate attention scheme keeps attention mass balanced across logarithmic distance ranges while maintaining sparse enough within-range attention and preserving local context.

- **Primary metric**: `range_mass_cv` (lower is better)
- **Constraint metrics**: `local_100_mass` (higher is better), `max_range_mass_share` (lower is better), `global_entropy` (lower is better)
- **How to run**: `bash scripts/method.sh` followed by `bash scripts/evaluate.sh outputs/attention_analysis/metrics.json`

## Primary: tiny_lm_train_short

Tests the paper's train-short/test-long language-modeling claim at reduced scale. A candidate trains a GPT-style model from scratch at 128-token context and is evaluated at 128, 256, and 512 tokens.

- **Primary metric**: `val_loss_4x` (lower is better)
- **Constraint metrics**: `val_loss_train` (lower is better), `param_count_M` (lower is better)
- **How to run**: `python method/tiny_lm_experiment.py` followed by `bash scripts/evaluate.sh`
