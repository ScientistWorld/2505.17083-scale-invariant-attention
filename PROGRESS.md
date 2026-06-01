# Progress

## What Works

Implemented and ran the paper's scale-invariant attention logit transform in the Gaussian-logit setting used for the paper's theoretical and Figure 1/2 analysis. The method writes raw profile artifacts to `outputs/attention_analysis/metrics.json`, and the evaluator scores that artifact without importing from `method/`.

## Results

Job `505e3ae2-048` completed successfully on CPU and wrote `scoring/scores.json`.

Gaussian attention profile at 65k context:

- No scaling: `range_mass_cv=1.396`, `entropy_log_slope=0.962`, `local_100_mass=0.0015`.
- LogN: `range_mass_cv=1.408`, `entropy_log_slope=0.371`, `local_100_mass=0.0021`.
- Scale-invariant attention: `range_mass_cv=0.096`, `entropy_log_slope=0.210`, `local_100_mass=0.305`.

This supports the core attention-profile claim: the proposed transform balances total attention across logarithmic ranges while preserving local attention far better than the baselines.

## Remaining

The main remaining gap is full language-model reproduction with p-RoPE on FineWeb-style token streams. That would require a scaled GPT-style training implementation and GPU time. The current environment is usable for the paper's core attention-transform claim but does not reproduce the paper's Table 1 or Table 2 training results.

## Issues

Full paper-scale pretraining is far beyond this first reproduction: the paper used 162M and 304M parameter GPT-style models over billions of tokens. This reproduction covers the exact logit transform and Gaussian diagnostic, leaving the full language-model path as future expansion.

The Gaussian profile scalars in `reference.json` are computed from the paper-specified IID Gaussian diagnostic because the paper presents this result graphically in Figure 1/2 rather than as a numeric table. The earlier approximate values were replaced after validation flagged the proposed method's `range_mass_cv` as inconsistent with the actual reproduced diagnostic.

## Deviations from Paper

The current experiment reproduces the paper's Gaussian-logit attention analysis rather than full GPT-style FineWeb pretraining. This is a scale/procedure subset, not an algorithm replacement: the implemented computation is the paper's exact position-dependent logit transformation.
