# Research Direction

## Research Problem

This benchmark is about dense-attention length generalization: how to make attention remain useful when an autoregressive language model is evaluated on contexts much longer than those used during training.

## Core Contribution

The paper's contribution is a distance-dependent transformation of attention logits that changes the total mass and sparsity profile across token-distance scales. Improvements should address this same kind of attention-logit or attention-distribution behavior.

## Approach Scope

Scientists should work on dense attention mechanisms for long-context language modeling, especially transformations or biases applied to logits as a function of token distance, context length, or learned attention statistics. Changes to positional encodings, normalization, and training schedules are in scope only when they support the same long-context dense-attention question.

## Out of Bounds

- Replacing dense attention with retrieval-augmented generation, external memory, chunk reranking, or sliding-window-only inference under the same experiment keys.
- Beating the benchmark by switching to a larger pretrained model while leaving the attention mechanism conceptually unchanged.
- Changing the task from long-context language modeling and retrieval to a different sequence problem.
