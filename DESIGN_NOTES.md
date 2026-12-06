> **Superseded.** These notes describe the earlier Gaussian-band split, which is no longer scored. The current design is documented in `HARDENING.md` and `briefing/evaluation.md`.

# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked for hardcoded method defaults in the split scripts. Neither script accepts or defaults a single method name; both score every method present in the method-produced attention artifact.
- Checked for cross-import leakage between `eval/train/` and `eval/test/`. The two evaluators duplicate their small scoring helpers and do not import from each other.
- Checked for early split score stubs. `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Checked metric definitions for paper-agreement patterns. The nonzero metrics measure attention profile, language-model loss, or retrieval accuracy rather than distance from paper-reported values.
- Ran `bash -n` on both split shell scripts. No shell syntax errors were found.

## Changes Made

- Removed the held-out evaluator's dependency on `scoring/scores_train.json`. Test scoring is now self-contained and enumerates methods directly from the same artifact interface as train scoring.
- Added explicit `_slice` markers to split score payloads so runner-produced train and test artifacts identify their slice without changing the method-result keys.
- Added `min_range_mass` as a split-aware constraint metric. This makes the split harder to game by rewarding methods that avoid starving any evaluated logarithmic distance band, not just methods that balance mass across the visible bands.
- Added `min_range_mass` to the full attention evaluator and to `scoring/reference.json` so the metric is known to the scoring schema.
- Added required metric descriptions throughout `scoring/reference.json`, including the existing unscored extension experiments.

## Runtime Concerns For Next Iteration

- The train/test split uses alternating logarithmic distance bands from the existing attention artifact: train scores bands 10-100 and 1000-10000, while test scores 100-1000 and 10000-65536. This should expose range-specific overfitting, but the runner should confirm the primary metric differs between produced `scores_train.json` and `scores_test.json`.
- The split evaluators intentionally score only range-derived metrics. Global metrics such as `local_100_mass` and `global_entropy` remain in the paper-level scorer but are not emitted by the split scorers because they would be identical across train and test and would dilute the anti-shortcut signal.
- The split remains a lightweight diagnostic rather than a full language-model or retrieval held-out evaluation. It is appropriate for quick improve-mode feedback, but it does not replace the paper's full long-context experiments.
- The paper markdown path provided in the prompt was not present in this filesystem during this pass, so metric-choice review used the existing workspace documentation and scoring metadata.
