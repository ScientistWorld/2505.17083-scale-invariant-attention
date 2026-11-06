# Scale-invariant Attention

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2505.17083"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2505.17083-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2505.17083](https://arxiv.org/abs/2505.17083) |
|:---|:---|
| **Domain** | Long-context language modeling / attention mechanisms |
| **TL;DR** | The paper modifies attention logits by distance so models trained on short contexts can retain useful local and global attention at much longer inference lengths. |

## Summary

The paper studies why dense attention mechanisms often fail when evaluated on contexts much longer than those used in training. It proposes formal scale-invariance criteria for total attention and attention sparsity across logarithmic distance ranges. Under a Gaussian-logit assumption, it derives a simple distance-dependent multiplicative and additive logit transform. Experiments pair the transform with p-RoPE in GPT-style models and report improved long-context validation loss and strong retrieval accuracy.

## Problem

Can a dense autoregressive attention mechanism trained on shorter contexts remain effective when evaluated on much longer contexts?

The core challenge is length generalization: a model should preserve language-modeling quality and retrieval ability when the context grows from the training length to substantially longer validation lengths.

## The paper's method

The paper introduces scale-invariant attention, a position-dependent transformation of attention logits designed so attention over logarithmic token ranges remains balanced while attention becomes relatively sparse at larger distances.

## Key results of the paper

- In the 162M train-at-4k setting, scale-invariant p-RoPE reports validation loss 3.244 at 4k, 3.235 at 16k, and 3.247 at 64k.
- On needle-in-a-haystack retrieval, scale-invariant p-RoPE reports 0.965, 0.969, and 0.969 accuracy at 4k, 16k, and 64k.
- The Gaussian-logit diagnostic shows the transform balances attention mass across logarithmic ranges while avoiding the local-attention collapse of global LogN scaling.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +115.5 |
| `gpt-5.6-terra-xhigh` | +111.2 |
| `gpt-5.5-xhigh` | +99.3 |
| `gpt-5.6-luna-xhigh` | +74.0 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2505.17083 --mode innovate --agent claude-code
sw evaluate 2505.17083
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

