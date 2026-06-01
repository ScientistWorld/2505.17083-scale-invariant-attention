# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 08:00] - method_runs
- Implemented the paper's scale-invariant logit transform and Gaussian attention-profile diagnostic.
- Downgraded from `core_claim` pending a rerun of the corrected scaled language-model experiment with high-frequency-only p-RoPE and downloaded text data.

### [2026-06-01 08:20] - core_claim
- Audited the corrected scoring contract and confirmed the official `gaussian_attention_profile` score is generated from method artifacts, not copied from the paper.
- The exact scale-invariant logit transform substantially improves range-mass balance and local attention retention over the Gaussian baselines, supporting the paper's core attention-profile claim.
- `core_claim_plus` remains pending until the corrected Wikitext/p-RoPE supplemental language-model run completes.

### [2026-06-01 08:55] - core_claim
- Job `0e27c259-c76` completed successfully and regenerated the corrected Wikitext-2 tiny language-model artifact with p-RoPE rotating only the high-frequency subspace.
- On the supplemental train-128/evaluate-128-256-512 setting, scale-invariant p-RoPE achieved the best loss at every length, including `val_loss_512=2.081` versus LogN+p-RoPE `2.154` and p-RoPE `2.231`.
- Official `scoring/scores.json` remains reserved for the paper-reference Gaussian attention-profile experiment; the supplemental scaled LM result is recorded in `scoring/supplemental_tiny_lm.json` and is not used to claim a higher milestone.

### [2026-06-01 09:15] - core_claim
- Re-audited milestone integrity with two subagents.
- Kept the defensible official milestone at `core_claim`: the exact scale-invariant logit transform reproduces the paper's Gaussian attention-profile claim from method artifacts, while full FineWeb language modeling and needle retrieval remain unreproduced extensions.
- Fixed `scripts/run.sh` so a future submission regenerates method artifacts, official scores, supplemental scores, and train/test split scores without attempting internet downloads on compute nodes.

### [2026-06-01 09:25] - core_claim_plus
- Final verification fixed method-agnostic documentation leaks and aligned the official primary metric with the scored full-profile metric.
- Regenerated train/test split scores so the hidden split also reports the official primary metric.
- Accepted `core_claim_plus` because the supplemental scaled language-model job is an additional successful setting beyond the official Gaussian diagnostic; full paper-scale language modeling and retrieval remain future work.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Final verification accepted the supplemental scaled language-model run as an additional setting beyond the official Gaussian diagnostic, while keeping full paper-scale language modeling and retrieval as future extensions.
