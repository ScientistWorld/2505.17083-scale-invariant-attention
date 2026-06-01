# Verification Report

## Initial Assessment

The workspace contained a working implementation of the paper's attention-logit computation, official scores for the Gaussian attention-profile diagnostic, train/test split evaluators, and a supplemental scaled language-model run. The prior milestone had been conservatively lowered to `core_claim`, but the completed supplemental run is a legitimate additional scaled setting, so `core_claim_plus` is justified with a clear limitation: official `scoring/scores.json` covers only the Gaussian diagnostic.

## Issues Found

- **Minor:** `briefing/evaluation.md` described reproduction-specific scripts and named method families, which leaked solution context into a method-agnostic file.
- **Minor:** `scoring/EXPERIMENTS.md` documented a supplemental experiment that is not present in `scoring/scores.json`.
- **Minor:** `scoring/reference.json` was temporarily changed to use the full-profile metric as the primary metric, which made train/test slice scores compare against paper-level full-profile baseline values.
- **Minor:** Official `scores.json` did not emit the split-aware primary metric name, even though the train/test split is designed around held-in and held-out distance ranges.
- **Cosmetic:** Generated root core dumps and Python cache files were present locally.

## Fixes Applied

- Rewrote `briefing/evaluation.md` to describe the problem and artifact contract without revealing implementation details.
- Trimmed `scoring/EXPERIMENTS.md` so it corresponds exactly to the official `gaussian_attention_profile` experiment in `scores.json`.
- Adjusted `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to keep guidance high-level and method-safe.
- Restored the official primary metric for `gaussian_attention_profile` to `slice_range_mass_cv`, which is the metric used by the train/test split and avoids treating slice values as paper-level full-profile values.
- Updated `eval/evaluate_attention.py` so official `scores.json` emits `slice_range_mass_cv` from the method artifact alongside the full-profile metrics.
- Regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`.
- Removed local generated core/cache files and verified all download URLs return HTTP 200.

## Final Judgment

The workspace is ready for gym use with one important scope limitation: the official reusable score is the Gaussian attention-profile benchmark, while full paper-scale language modeling and retrieval are preserved as future extension references. Improve-mode agents can build on the provided method and supplemental run; from-scratch agents can use the method-agnostic problem/evaluation docs and evaluator without importing `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: official scoring covers the Gaussian attention-profile diagnostic, not the full paper-scale language-model and retrieval experiments.
