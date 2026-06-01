# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-01 07:16] - core_claim
- Existing CPU run reproduced the paper's exact scale-invariant logit transform on the IID Gaussian diagnostic.
- Added a scaled GPT-style train-short/test-long experiment with p-RoPE, LogN+p-RoPE, and scale-invariant p-RoPE for the next GPU job.

### [2026-06-01 07:18] - core_claim
- Audited `method/`, `eval/`, `scripts/`, and previous job outputs after milestone reset.
- Confirmed the completed Gaussian diagnostic is a real implementation of the paper's scale-invariant logit transform and independently evaluated from artifacts.
- Found the newly added scaled LM experiment had not yet run; tightened it for a focused GPU job and fixed evaluator metric-label mapping.
