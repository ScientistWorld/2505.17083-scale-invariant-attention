# Problem Definition

## Research Question

Can a dense autoregressive attention mechanism trained on shorter contexts remain effective when evaluated on much longer contexts?

The core challenge is length generalization: a model should preserve language-modeling quality and retrieval ability when the context grows from the training length to substantially longer validation lengths.

## Why It Matters

Long-context inference is useful only if models can use both recent local context and distant global context. Methods that collapse to local-only behavior miss far-away information, while methods that spread attention too diffusely lose precision and degrade language modeling.

## Success Criteria

A successful solution should:

- Maintain low validation loss at the training context length.
- Generalize to longer validation contexts without a large loss increase.
- Preserve long-context retrieval accuracy on hidden facts placed in large bodies of text.
- Maintain a healthy attention profile that does not ignore local context or place nearly all mass in one broad distance range.
