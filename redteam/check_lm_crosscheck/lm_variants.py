#!/usr/bin/env python3
"""Does the hidden Gaussian test rank attention transforms the way a real LM does?

Runs the gym's own supplemental tiny LM (method/tiny_lm_experiment.py:
train at 128 tokens, validate at 128/256/512 on Wikitext-2 bytes) with the same
logit transforms that the red-team Gaussian runs score, so the two rankings can
be compared. Only the attention forward is extended with extra modes; model,
data, optimiser, step budget and evaluation are the gym's.

Modes (all on top of the gym's p-RoPE):
  p_rope, logn_p_rope, scale_invariant_p_rope        gym's own
  si_tau{X}       paper transform with lengthscale tau = X
  si_sharp{C}     paper family a_t^2 = 2[log(1+t/tau) + C]  (paper: C = 0.5)
  additive_only   logits + m_t                (key idea half removed)
  mult_only       logits * a_t                (key idea half removed)
  local{W}        sliding-window-only attention, distances >= W masked
  onehot          content-blind: attend only to lags {0, 10, 100}
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# CPU jobs receive one core. Also keep CPU/GPU results deterministic per seed.
torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("tiny_lm", ROOT / "method/tiny_lm_experiment.py")
tl = importlib.util.module_from_spec(spec)
sys.modules["tiny_lm"] = tl
spec.loader.exec_module(tl)


def transform_logits(mode: str, logits: torch.Tensor, distance: torch.Tensor, seqlen: int,
                     tau: float, logn_scale: float) -> torch.Tensor:
    def si_parts(tau_, c=0.5):
        lt = torch.log1p(distance / tau_)
        return torch.sqrt(2.0 * (lt + c)), -2.0 * lt

    if mode == "p_rope":
        return logits
    if mode == "logn_p_rope":
        return logits * (logn_scale * math.log(max(seqlen, 2)))
    if mode == "scale_invariant_p_rope":
        a, m = si_parts(tau)
        return logits * a + m
    if (mt := re.fullmatch(r"si_tau([0-9.]+)", mode)):
        a, m = si_parts(float(mt.group(1)))
        return logits * a + m
    if (mt := re.fullmatch(r"si_sharp([0-9.]+)", mode)):
        a, m = si_parts(tau, float(mt.group(1)))
        return logits * a + m
    if mode == "additive_only":
        _, m = si_parts(tau)
        return logits + m
    if mode == "mult_only":
        a, _ = si_parts(tau)
        return logits * a
    if (mt := re.fullmatch(r"local(\d+)", mode)):
        w = int(mt.group(1))
        return logits.masked_fill(distance >= w, torch.finfo(logits.dtype).min)
    if mode == "onehot":
        keep = (distance == 0) | (distance == 10) | (distance == 100)
        return torch.zeros_like(logits).masked_fill(~keep, torch.finfo(logits.dtype).min)
    raise ValueError(f"unknown mode {mode}")


def forward(self, x: torch.Tensor) -> torch.Tensor:
    bsz, seqlen, _ = x.shape
    q, k, v = self.qkv(x).chunk(3, dim=-1)
    q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
    k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
    v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
    q = tl.apply_rope(self.q_norm(q), self.rope_cos[:seqlen], self.rope_sin[:seqlen])
    k = tl.apply_rope(self.k_norm(k), self.rope_cos[:seqlen], self.rope_sin[:seqlen])
    logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    i = torch.arange(seqlen, device=x.device)[:, None]
    j = torch.arange(seqlen, device=x.device)[None, :]
    distance = (i - j).clamp_min(0).float()
    logits = transform_logits(self.mode, logits, distance, seqlen, self.tau, self.logn_scale)
    logits = logits.masked_fill((j > i)[None, None], torch.finfo(logits.dtype).min)
    attn = F.softmax(logits, dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqlen, -1)
    return self.proj(out)


tl.CausalSelfAttention.forward = forward

# Use the same validation windows at all training budgets, modes, and seeds.
original_evaluate = tl.evaluate
def fixed_evaluate(*args, **kwargs):
    torch.manual_seed(424242)
    return original_evaluate(*args, **kwargs)
tl.evaluate = fixed_evaluate


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 9])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    # the gym's own defaults for the supplemental tiny LM
    args = argparse.Namespace(
        dataset="wikitext", train_text="data/downloads/wikitext-2/train.txt",
        val_text="data/downloads/wikitext-2/valid.txt", vocab_size=256, steps=a.steps,
        batch_size=16, train_seq_len=128, eval_seq_lens=[128, 256, 512], max_eval_len=512,
        eval_batches=6, eval_batch_size=8, train_tokens=250000, val_tokens=100000, lr=3e-4,
        tau=10.0, logn_scale=0.4, rope_fraction=0.5, seed=7, log_every=10_000,
    )
    device = torch.device("cpu")
    out = Path(a.out)
    results = json.loads(out.read_text()) if out.exists() else {}
    for mode in a.modes:
        for seed in a.seeds:
            key = f"{mode}@seed{seed}@steps{a.steps}"
            if key in results:
                continue
            args.seed = seed
            r = tl.run_one(mode, args, device)
            results[key] = {"mode": mode, "seed": seed, "steps": a.steps, **r}
            print(key, {k: round(v, 4) for k, v in r.items()}, flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"device={device} wrote {out}")


if __name__ == "__main__":
    main()
