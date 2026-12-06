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

### [2026-12-06 04:00] - core_claim_plus
- Hardening (iteration 11) replaced the Gaussian-summary hidden test with the paper's own problem at a scaled size: FineWeb GPT pretraining at 256 tokens, zero-shot validation loss at 1x/4x/16x, and 3-needle retrieval after 300 fine-tuning steps, scored from submitted weights + attention module, mean of 5 seeds.
- Scale-invariant p-RoPE (tau = 1 from the paper's sweep procedure on the dev split) has the best 16x loss (4.398) and 4x/16x retrieval (0.776/0.633) of all methods; LogN + p-RoPE 4.593 / 0.546 / 0.354, ALiBi 4.516, p-RoPE 5.587, RoPE 5.630, NoPE 7.125 (hidden test). Full paper scale (162M, 4k/64k) is not reproduced.
- See HARDENING.md for gates, shortcuts and headroom.

## Stop Justification
- Completed at milestone `core_claim_plus`.
