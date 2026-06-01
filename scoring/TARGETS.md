# Evaluation Targets

## Primary: gaussian_attention_profile

Tests whether a candidate attention scheme keeps attention mass balanced across logarithmic distance ranges while maintaining sparse enough within-range attention and preserving local context.

- **Primary metric**: `range_mass_cv` (lower is better)
- **Constraint metrics**: `local_100_mass` (higher is better), `max_range_mass_share` (lower is better), `global_entropy` (lower is better)
- **How to run**: `bash scripts/method.sh` followed by `bash scripts/evaluate.sh outputs/attention_analysis/metrics.json`

## Paper Extension: language_model_train4k

The paper's full language-model target is the 162M GPT-style train-at-4k/evaluate-at-4k-16k-64k setting in `scoring/reference.json`. This workspace includes a supplemental tiny scaled run in `method/tiny_lm_experiment.py`, but official paper-reference scoring should use a separate experiment key unless the full FineWeb-style protocol is implemented.
