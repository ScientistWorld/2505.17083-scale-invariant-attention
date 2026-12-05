# Paper's Method

## Key Contribution

The paper introduces scale-invariant attention, a position-dependent transformation of attention logits designed so attention over logarithmic token ranges remains balanced while attention becomes relatively sparse at larger distances.

## Approach

For a query attending to a key `t` positions in the past, the method transforms a base attention logit `L_bar_t` as:

```text
L_t = a_t * L_bar_t + m_t
a_t = sqrt(1 + 2 * log(1 + t / tau))
m_t = -2 * log(1 + t / tau)
```

The simplified form uses the paper's boundary condition `a_0^2 = 1` and `m_0 = 0`, giving `alpha = beta = exp(0.5)`. The paper selects `tau = 10` in experiments.

In this benchmark's scaled setup (training context 256 instead of 4096), the reference implementation re-ran the paper's τ sweep (Appendix H: train at the training length for several τ and compare validation losses) on the public development split and uses the selected `tau = 1`. Positional constants are expressed relative to the paper's 4096-token training context (p-RoPE base 1024 → 64, RoPE base 10000 → 625, ALiBi slopes ×16). Each method is trained with five seeds.

In full language-model experiments, the transform is paired with p-RoPE in a GPT-2-style model using RMSNorm, squared ReLU, QK normalization, and dense attention. p-RoPE applies rotary position embeddings only to the high-frequency subspace and leaves low-frequency/high-wavelength pairs unrotated. The paper also evaluates related baselines such as RoPE, p-RoPE, LogN scaling, and ALiBi.

## Main Claims

Primary claims:

- The logit transform gives scale-invariant total attention under a Gaussian-logit assumption.
- The transform empirically gives weak scale-invariant attention sparsity.
- When paired with p-RoPE, it improves long-context validation loss when training at short context and evaluating at longer contexts.

Secondary claim:

- The method preserves long-context retrieval performance on a needle-in-a-haystack task.
