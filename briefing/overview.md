# Overview

- **Paper ID:** 2505.17083
- **Title:** Scale-invariant Attention
- **Domain:** Long-context language modeling / attention mechanisms
- **TL;DR:** The paper modifies attention logits by distance so models trained on short contexts can retain useful local and global attention at much longer inference lengths.

## Short Summary

The paper studies why dense attention mechanisms often fail when evaluated on contexts much longer than those used in training. It proposes formal scale-invariance criteria for total attention and attention sparsity across logarithmic distance ranges. Under a Gaussian-logit assumption, it derives a simple distance-dependent multiplicative and additive logit transform. Experiments pair the transform with p-RoPE in GPT-style models and report improved long-context validation loss and strong retrieval accuracy.

## Key Results

- In the 162M train-at-4k setting, scale-invariant p-RoPE reports validation loss 3.244 at 4k, 3.235 at 16k, and 3.247 at 64k.
- On needle-in-a-haystack retrieval, scale-invariant p-RoPE reports 0.965, 0.969, and 0.969 accuracy at 4k, 16k, and 64k.
- The Gaussian-logit diagnostic shows the transform balances attention mass across logarithmic ranges while avoiding the local-attention collapse of global LogN scaling.
