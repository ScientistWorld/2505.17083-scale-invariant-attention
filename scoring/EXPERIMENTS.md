# Experiment Overview

## gaussian_attention_profile

This experiment tests whether an attention scheme has the distance-profile properties needed for long-context use: balanced total attention across near and far token ranges, non-diffuse attention within broad ranges, and retained attention to recent tokens. It is a lightweight diagnostic for the paper's central attention-behavior claim before running full language-model training.

The current reproduced scores for this experiment come from IID Gaussian logits at 65k context length, matching the paper's diagnostic setting rather than the full language-model training setting.

## Supplemental Tiny LM

This experiment tests whether the attention mechanism improves short-to-long context language modeling when the model is trained only at the short context length. It is intentionally small enough to run within the benchmark budget while preserving the high-level protocol: train from scratch at one context length, then evaluate the same model at longer contexts.

The tiny run is documented in `PROGRESS.md` and `scoring/supplemental_tiny_lm.json` as a scaled diagnostic. It is not part of the official `reference.json` paper-number contract because the paper did not report this Wikitext-2 byte-stream setting.
