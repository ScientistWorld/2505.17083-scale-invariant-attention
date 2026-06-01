# Experiment Overview

## gaussian_attention_profile

This experiment tests whether an attention scheme has the distance-profile properties needed for long-context use: balanced total attention across near and far token ranges, non-diffuse attention within broad ranges, and retained attention to recent tokens. It is a lightweight diagnostic for the paper's central attention-behavior claim before running full language-model training.

The current reproduced scores for this experiment come from fixed random base logits at 65k context length. The benchmark evaluates scientific quantities directly: range-mass balance, within-range concentration, recent-context mass, and collapse avoidance. It does not reward matching published values for their own sake.
