# Research Direction

## Research Problem

This benchmark is about dense-attention length generalization: how to make attention remain useful when an autoregressive language model is evaluated on contexts much longer than those used during training.

## Core Contribution

The benchmark focuses on controlling how dense attention distributes probability mass and concentration across short and long token-distance ranges. Improvements should address this same kind of attention-distribution behavior.

## Approach Scope

Scientists should work on dense attention mechanisms for long-context language modeling. Changes to attention scoring, positional information, normalization, or training schedules are in scope only when they support the same long-context dense-attention question.

## Out of Bounds

- Replacing dense attention with retrieval-augmented generation, external memory, chunk reranking, or sliding-window-only inference under the same experiment keys.
- Beating the benchmark by switching to a larger pretrained model while leaving the attention mechanism conceptually unchanged.
- Changing the task from long-context language modeling and retrieval to a different sequence problem.
