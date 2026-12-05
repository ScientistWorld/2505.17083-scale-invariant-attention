# Problem Definition

## Research Question

Can a dense autoregressive attention mechanism trained on shorter contexts remain effective when evaluated on much longer contexts?

The core challenge is length generalization: a model should preserve language-modeling quality and retrieval ability when the context grows from the training length to substantially longer validation lengths, without ever training at those longer lengths.

## Why It Matters

Long-context inference is useful only if models can use both recent local context and distant global context. Methods that collapse to local-only behavior miss far-away information, while methods that spread attention too diffusely lose precision and degrade language modeling. Training directly at long contexts is expensive, so attention that generalizes zero-shot from short training contexts is valuable.

## Setting in this benchmark

A fixed GPT-style model (6 layers, width 384, GPT-2 vocabulary) is pretrained from scratch on FineWeb at a 256-token context with a fixed data order and token budget, then fine-tuned briefly on a fact-retrieval task, also at 256 tokens. It is then evaluated at 256, 1024 and 4096 tokens (1x, 4x and 16x the training length). The ratios mirror a 4k-train / 16k / 64k evaluation at a scale that fits a single GPU.

## Success Criteria

A successful solution should:

- Maintain low validation loss at the training context length.
- Generalize to 4x and 16x longer validation contexts without a large loss increase.
- Retrieve facts placed anywhere in contexts 4x and 16x longer than any seen in training.
- Do this reliably across independently trained seeds, at the same model size, data and training budget.
