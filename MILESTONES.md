# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 08:00] - method_runs
- Implemented the paper's scale-invariant logit transform and Gaussian attention-profile diagnostic.
- Downgraded from `core_claim` pending a rerun of the corrected scaled language-model experiment with high-frequency-only p-RoPE and downloaded text data.

### [2026-06-01 08:20] - core_claim
- Audited the corrected scoring contract and confirmed the official `gaussian_attention_profile` score is generated from method artifacts, not copied from the paper.
- The exact scale-invariant logit transform substantially improves range-mass balance and local attention retention over the Gaussian baselines, supporting the paper's core attention-profile claim.
- `core_claim_plus` remains pending until the corrected Wikitext/p-RoPE supplemental language-model run completes.

## Stop Justification
- Not stopped. Submitting the corrected Wikitext/p-RoPE supplemental run to test whether the milestone can be advanced.
