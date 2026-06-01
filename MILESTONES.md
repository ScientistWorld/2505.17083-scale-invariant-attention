# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 07:15] - none
- Read the paper and identified the scale-invariant attention transform.
- Implemented the transform and a Gaussian-logit attention-profile benchmark.
- Prepared scripts and scoring for a first CPU job.

### [2026-06-01 07:30] - core_claim
- Ran the paper's scale-invariant logit transform end-to-end on IID Gaussian logits at 65k context.
- Reproduced the central attention-profile effect: range-mass CV dropped from 1.396 for no scaling and 1.408 for LogN to 0.096 for scale-invariant attention.
- Verified the local-context constraint: local-100 attention mass was 0.305 for scale-invariant attention versus 0.0015 for no scaling and 0.0021 for LogN.
- `python validate.py --compare` passed after writing real `scoring/scores.json`.

## Stop Justification
- Completed at milestone `core_claim`.
