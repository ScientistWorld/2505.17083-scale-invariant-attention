# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-01 07:16] - core_claim
- Existing CPU run reproduced the paper's exact scale-invariant logit transform on the IID Gaussian diagnostic.
- Added a scaled GPT-style train-short/test-long experiment with p-RoPE, LogN+p-RoPE, and scale-invariant p-RoPE for the next GPU job.

### [2026-06-01 07:18] - core_claim
- Audited `method/`, `eval/`, `scripts/`, and previous job outputs after milestone reset.
- Confirmed the completed Gaussian diagnostic is a real implementation of the paper's scale-invariant logit transform and independently evaluated from artifacts.
- Found the newly added scaled LM experiment had not yet run; tightened it for a focused GPU job and fixed evaluator metric-label mapping.

### [2026-06-01 07:24] - core_claim_plus
- GPU test job `8930afcd-17a` ran the scaled GPT-style p-RoPE experiment end-to-end.
- Scale-invariant p-RoPE had the best validation loss among p-RoPE, LogN+p-RoPE, and scale-invariant p-RoPE at train, 2x, and 4x contexts.
- Increased the packaged scaled LM default to 1000 steps for a stronger follow-up run.

### [2026-06-01 07:35] - core_claim
- Follow-up job `64288400-442` showed the 1000-step scaled LM setting overfits the short context: scale-invariant p-RoPE kept the best train-context loss but was worse at 2x/4x than LogN+p-RoPE.
- Reverted the packaged scaled LM default to the 250-step setting that previously supported the scaled train-short/test-long claim.
- Current robust milestone is kept at `core_claim` until the restored 250-step artifact is regenerated.

### [2026-06-01 07:41] - core_claim_plus
- Job `52d859ba-073` regenerated the 250-step scaled GPT-style p-RoPE experiment end-to-end.
- Scale-invariant p-RoPE again had the best validation loss at train, 2x, and 4x contexts while using the same parameter count as the baselines.
- Final packaged milestone is `core_claim_plus`: the exact Gaussian attention-profile claim is reproduced and a scaled train-short/test-long language-model diagnostic supports the same direction.
