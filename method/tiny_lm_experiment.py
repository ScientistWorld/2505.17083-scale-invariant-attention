#!/usr/bin/env python3
"""Scaled language-model length-generalization experiment.

This is a reduced-resource version of the paper's Table 1 procedure: train a
GPT-style causal LM from scratch at one context length and evaluate at longer
contexts. The implementation keeps the paper's relevant attention computation:
p-RoPE positional rotation plus either no logit scaling, LogN scaling, or the
scale-invariant distance-dependent transform.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    max_len: int = 512
    dropout: float = 0.0


def make_stream(length: int, vocab_size: int, seed: int) -> torch.Tensor:
    """Generate a deterministic nontrivial token stream with multi-scale rules."""

    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab_size, (length,), generator=g)
    for i in range(64, length):
        if i % 17 == 0:
            x[i] = (x[i - 1] + x[i - 16] + 7) % vocab_size
        elif i % 29 == 0:
            x[i] = (x[i - 7] ^ x[i - 31]) % vocab_size
        elif i % 5 == 0:
            x[i] = (3 * x[i - 3] + 11) % vocab_size
        else:
            x[i] = (x[i - 1] + x[i - 4] + i) % vocab_size
    return x


def make_text_stream(path: str, length: int, vocab_size: int) -> torch.Tensor:
    """Load a fixed byte-level stream from a downloaded text corpus."""

    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError(f"text corpus is empty: {path}")
    tokens = torch.tensor(list(raw), dtype=torch.long)
    if vocab_size < 256:
        tokens = tokens.remainder(vocab_size)
    if tokens.numel() < length:
        repeats = math.ceil(length / tokens.numel())
        tokens = tokens.repeat(repeats)
    return tokens[:length].clone()


def batch_from_stream(stream: torch.Tensor, batch_size: int, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, stream.numel() - seq_len - 1, (batch_size,))
    xs = torch.stack([stream[s : s + seq_len] for s in starts]).to(device)
    ys = torch.stack([stream[s + 1 : s + seq_len + 1] for s in starts]).to(device)
    return xs, ys


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: Config, mode: str, tau: float, logn_scale: float, rope_fraction: float) -> None:
        super().__init__()
        self.mode = mode
        self.tau = tau
        self.logn_scale = logn_scale
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        if not (0.0 <= rope_fraction <= 1.0):
            raise ValueError("rope_fraction must be between 0 and 1")

        pair_count = self.head_dim // 2
        inv_freq = 1.0 / (1024.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
        freqs = torch.einsum("i,j->ij", torch.arange(cfg.max_len).float(), inv_freq)
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        # p-RoPE keeps only the highest-frequency RoPE pairs and leaves the
        # lower-frequency/high-wavelength pairs as identity (NoPE).
        rotate_pairs = round(pair_count * rope_fraction)
        pair_mask = torch.arange(pair_count) < rotate_pairs
        dim_mask = torch.repeat_interleave(pair_mask, 2)
        cos[:, ~dim_mask] = 1.0
        sin[:, ~dim_mask] = 0.0
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(self.q_norm(q), self.rope_cos[:seqlen], self.rope_sin[:seqlen])
        k = apply_rope(self.k_norm(k), self.rope_cos[:seqlen], self.rope_sin[:seqlen])

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        i = torch.arange(seqlen, device=x.device)[:, None]
        j = torch.arange(seqlen, device=x.device)[None, :]
        distance = (i - j).clamp_min(0).float()
        mask = j > i

        if self.mode == "logn_p_rope":
            logits = logits * (self.logn_scale * math.log(max(seqlen, 2)))
        elif self.mode == "scale_invariant_p_rope":
            log_term = torch.log1p(distance / self.tau)
            a = torch.sqrt(1.0 + 2.0 * log_term)
            m = -2.0 * log_term
            logits = logits * a[None, None, :, :] + m[None, None, :, :]
        elif self.mode != "p_rope":
            raise ValueError(f"unknown mode {self.mode}")

        logits = logits.masked_fill(mask[None, None, :, :], torch.finfo(logits.dtype).min)
        attn = F.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, cfg: Config, mode: str, tau: float, logn_scale: float, rope_fraction: float) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg, mode, tau, logn_scale, rope_fraction)
        self.mlp_norm = RMSNorm(cfg.d_model)
        self.mlp_fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.mlp_proj = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        h = self.mlp_norm(x)
        x = x + self.mlp_proj(F.relu(self.mlp_fc(h)).square())
        return x


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config, mode: str, tau: float, logn_scale: float, rope_fraction: float) -> None:
        super().__init__()
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.emb_norm = RMSNorm(cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, mode, tau, logn_scale, rope_fraction) for _ in range(cfg.n_layers)])
        self.out_norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb_norm(self.tok(idx))
        for block in self.blocks:
            x = block(x)
        return self.head(self.out_norm(x))


@torch.no_grad()
def evaluate(model: nn.Module, stream: torch.Tensor, seq_lens: list[int], batches: int, batch_size: int, device: torch.device) -> dict[str, float]:
    model.eval()
    losses = {}
    for seq_len in seq_lens:
        total = 0.0
        for _ in range(batches):
            x, y = batch_from_stream(stream, batch_size, seq_len, device)
            total += F.cross_entropy(model(x).view(-1, model.head.out_features), y.reshape(-1)).item()
        losses[f"val_loss_{seq_len}"] = total / batches
    return losses


def run_one(mode: str, args: argparse.Namespace, device: torch.device) -> dict[str, float]:
    torch.manual_seed(args.seed)
    cfg = Config(vocab_size=args.vocab_size, max_len=args.max_eval_len)
    if args.dataset == "wikitext":
        train_stream = make_text_stream(args.train_text, args.train_tokens, cfg.vocab_size)
        val_stream = make_text_stream(args.val_text, args.val_tokens, cfg.vocab_size)
    else:
        train_stream = make_stream(args.train_tokens, cfg.vocab_size, args.seed)
        val_stream = make_stream(args.val_tokens, cfg.vocab_size, args.seed + 1000)
    model = TinyGPT(cfg, mode, args.tau, args.logn_scale, args.rope_fraction).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    model.train()
    for step in range(args.steps):
        x, y = batch_from_stream(train_stream, args.batch_size, args.train_seq_len, device)
        loss = F.cross_entropy(model(x).view(-1, cfg.vocab_size), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % args.log_every == 0:
            print(f"{mode} step {step + 1}/{args.steps} train_loss={loss.item():.4f}", flush=True)
    metrics = evaluate(model, val_stream, args.eval_seq_lens, args.eval_batches, args.eval_batch_size, device)
    metrics["param_count_M"] = sum(p.numel() for p in model.parameters()) / 1_000_000
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/tiny_lm/metrics.json")
    parser.add_argument("--modes", nargs="+", default=["p_rope", "logn_p_rope", "scale_invariant_p_rope"])
    parser.add_argument("--dataset", choices=["wikitext", "procedural"], default="wikitext")
    parser.add_argument("--train-text", default="data/downloads/wikitext-2/train.txt")
    parser.add_argument("--val-text", default="data/downloads/wikitext-2/valid.txt")
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-seq-len", type=int, default=128)
    parser.add_argument("--eval-seq-lens", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--max-eval-len", type=int, default=512)
    parser.add_argument("--eval-batches", type=int, default=6)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--train-tokens", type=int, default=250000)
    parser.add_argument("--val-tokens", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--logn-scale", type=float, default=0.4)
    parser.add_argument("--rope-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {mode: run_one(mode, args, device) for mode in args.modes}
    artifact = {
        "metadata": {
            "train_seq_len": args.train_seq_len,
            "eval_seq_lens": args.eval_seq_lens,
            "steps": args.steps,
            "seed": args.seed,
            "device": str(device),
            "dataset": args.dataset,
            "rope_fraction": args.rope_fraction,
        },
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
