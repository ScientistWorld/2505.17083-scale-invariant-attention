# Research Direction

## Research Problem

This benchmark is about dense-attention length generalization: making attention remain useful when an autoregressive language model is evaluated on contexts much longer (4x and 16x) than those used during training, without training at those lengths.

## Core Contribution

The benchmark focuses on how dense attention distributes probability mass and concentration across short and long token distances, and how positional information is represented, so that a model trained at a short context neither loses local context nor diffuses or misplaces its attention at long contexts. Improvements should address this kind of attention behavior.

## Approach Scope

In scope: changes to how attention logits are computed from queries and keys (positional encodings, distance- or length-dependent transformations, normalization and scaling of logits, learned attention parameters), and changes to the training procedure (optimizer, schedule, initialization, auxiliary losses) that stay within the fixed data, context length and token budget in `scoring/CONSTRAINTS.md`.

## Out of Bounds

- Training or fine-tuning on sequences longer than the 256-token training context, or spending more training tokens or steps than the fixed budget.
- Replacing dense attention with retrieval-augmented generation, external memory or a sliding window that discards distant tokens.
- Using pretrained weights, other corpora, the development-split text, or test-time adaptation.
- Selecting seeds by their scores.
