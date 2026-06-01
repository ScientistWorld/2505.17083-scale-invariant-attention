# Progress

## What Works

Implemented the paper's scale-invariant attention logit transform and a Gaussian-logit attention-profile experiment. The method writes raw profile artifacts to `outputs/attention_analysis/metrics.json`, and the evaluator scores that artifact without importing from `method/`.

## Results

Pending compute job. The current target is the paper's Gaussian attention-property claim, not yet the full FineWeb language-model training run.

## Remaining

Run the submitted job and inspect `scoring/scores.json`. If the Gaussian diagnostic supports the claim, expand toward a scaled language-model experiment with the same logit transform and p-RoPE.

## Issues

Full paper-scale pretraining is far beyond a first smoke test: the paper used 162M and 304M parameter GPT-style models over billions of tokens. This reproduction starts with the paper's theoretical Gaussian-logit experiment and leaves the full language-model path as the next expansion.

## Deviations from Paper

The current experiment reproduces the paper's Gaussian-logit attention analysis rather than full GPT-style FineWeb pretraining. This is a scale/procedure subset, not an algorithm replacement: the implemented computation is the paper's exact position-dependent logit transformation.
