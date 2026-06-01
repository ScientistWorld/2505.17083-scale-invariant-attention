# Evaluation Targets

## Primary: gaussian_attention_profile

Tests whether a candidate attention scheme keeps attention mass balanced across logarithmic distance ranges while maintaining sparse enough within-range attention and preserving local context.

- **Primary metric**: `slice_range_mass_cv` (lower is better; `range_mass_cv` is also reported for the full profile)
- **Constraint metrics**: `local_100_mass` (higher is better), `max_range_mass_share` (lower is better), `global_entropy` (lower is better)
- **How to run**: `bash scripts/method.sh` followed by `bash scripts/evaluate.sh outputs/attention_analysis/metrics.json`

## Unscored Paper Extensions

The full language-model and retrieval experiments are preserved in `scoring/reference.json` as future extension references, but they are not current scored targets because this workspace has not reproduced those full-scale settings. A small scaled language-model run is documented in `PROGRESS.md` and `scoring/supplemental_tiny_lm.json`; it should not be scored under a paper experiment key unless the full reported protocol is implemented.
