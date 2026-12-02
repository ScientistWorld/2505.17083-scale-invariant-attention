"""GPT-style model for the scaled length-generalization experiments.

Architecture (modded-nanogpt family used by the paper, Appendix G.1, scaled
down): gain-free RMSNorm on token embeddings, before attention / MLP and on
the final output; squared-ReLU MLP; QK normalization; untied LM head; no
biases. The trunk matches the fixed architecture the evaluators run. All
positional and attention-logit computation lives in ``AttentionLogits``,
which is exported as a TorchScript module ``forward(q, k, layer) -> logits``.

Attention variants (Sec. 3 and 4 of the paper):
  scale_invariant  L_t = a_t * S_t + m_t, a_t = sqrt(1 + 2 log(1 + t/tau)),
                   m_t = -2 log(1 + t/tau)  (alpha = beta = e^0.5 boundary
                   condition, Eq. 16, t = query index - key index)
  logn             S_t * s_h log(n), n = number of visible keys, learned s_h
  alibi            S_t - slope_h * t
  none             S_t
Positional rotations: RoPE (base 10000 at the paper's 4k context), p-RoPE
(modded-nanogpt half-truncated RoPE: angular frequencies
(1/1024)^linspace(0, 1, d/4) on a quarter of the dimensions and zero frequency
on the rest, at the paper's 4k context), or none (NoPE). Bases and ALiBi
slopes are rescaled by ``pos_scale`` = 4096 / training length so that the
scaled-down model sees the same regime relative to its training context.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 50304
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


PAPER_TRAIN_LEN = 4096

MODES = {
    "none": 0,
    "logn": 1,
    "scale_invariant": 2,
    "alibi": 3,
    "window": 4,
    "si_additive": 5,
    "si_multiplicative": 6,
    "si_learned_tau": 7,
}
ROPES = {"none": 0, "rope": 1, "p_rope": 2}

# name -> AttentionLogits keyword arguments
VARIANTS: dict[str, dict] = {
    "scale_invariant_p_rope": {"mode": "scale_invariant", "rope": "p_rope"},
    "p_rope": {"mode": "none", "rope": "p_rope"},
    "logn_p_rope": {"mode": "logn", "rope": "p_rope"},
    "rope": {"mode": "none", "rope": "rope"},
    "alibi": {"mode": "alibi", "rope": "none"},
    "nope": {"mode": "none", "rope": "none"},
    "scale_invariant_rope": {"mode": "scale_invariant", "rope": "rope"},
    "si_additive_only_p_rope": {"mode": "si_additive", "rope": "p_rope"},
    "si_multiplicative_only_p_rope": {"mode": "si_multiplicative", "rope": "p_rope"},
    "si_learned_tau_p_rope": {"mode": "si_learned_tau", "rope": "p_rope"},
    "local_window_p_rope": {"mode": "window", "rope": "p_rope"},
}


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos + x2 * sin
    y2 = x2 * cos - x1 * sin
    return torch.cat((y1, y2), dim=-1)


def alibi_slopes(n_heads: int) -> torch.Tensor:
    def pow2(n: int) -> list[float]:
        start = 2.0 ** (-(2.0 ** -(math.log2(n) - 3)))
        return [start * start**i for i in range(n)]

    if math.log2(n_heads).is_integer():
        slopes = pow2(n_heads)
    else:
        closest = 2 ** math.floor(math.log2(n_heads))
        slopes = pow2(closest) + pow2(2 * closest)[0::2][: n_heads - closest]
    return torch.tensor(slopes, dtype=torch.float32)


class AttentionLogits(nn.Module):
    """Computes pre-mask attention logits from raw per-head queries and keys."""

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        mode: str = "scale_invariant",
        rope: str = "p_rope",
        tau: float = 10.0,
        rope_fraction: float = 0.5,
        window: int = 10,
        train_len: int = 256,
        pos_scale: float = PAPER_TRAIN_LEN / 256,
    ) -> None:
        super().__init__()
        self.mode = MODES[mode]
        self.rope = ROPES[rope]
        self.tau = float(tau)
        self.window = int(window)
        self.inv_sqrt_d = 1.0 / math.sqrt(head_dim)
        half = head_dim // 2
        # Positional length constants are expressed relative to the paper's
        # 4096-token training context: with pos_scale = 4096 / 256 the longest
        # rotary wavelength and the ALiBi penalty at the training length match
        # the paper's regime (p-RoPE base 1024 -> 64, RoPE base 10000 -> 625,
        # ALiBi slopes x16).
        if rope == "rope":
            base = 10000.0 / pos_scale
            freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        elif rope == "p_rope":
            n_rot = int(round(half * rope_fraction))
            base = 1024.0 / pos_scale
            freq = torch.cat([(1.0 / base) ** torch.linspace(0.0, 1.0, n_rot), torch.zeros(half - n_rot)])
        else:
            freq = torch.zeros(half)
        self.register_buffer("freq", freq.float())
        self.register_buffer("alibi_slope", alibi_slopes(n_heads) * pos_scale)
        if self.mode == MODES["logn"]:
            self.logn_s = nn.Parameter(torch.full((n_layers, n_heads), 1.0 / math.log(train_len)))
        else:
            self.register_buffer("logn_s", torch.zeros(n_layers, n_heads))
        if self.mode == MODES["si_learned_tau"]:
            self.log_tau = nn.Parameter(torch.full((n_layers, n_heads), math.log(tau)))
        else:
            self.register_buffer("log_tau", torch.zeros(n_layers, n_heads))

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        T = q.size(-2)
        q = rms_norm(q.float())
        k = rms_norm(k.float())
        if self.rope != 0:
            pos = torch.arange(T, device=q.device, dtype=torch.float32)
            theta = pos[:, None] * self.freq[None, :]
            cos = theta.cos()
            sin = theta.sin()
            q = rotate(q, cos, sin)
            k = rotate(k, cos, sin)
        s = torch.matmul(q, k.transpose(-1, -2)) * self.inv_sqrt_d
        if self.mode == 0:
            return s
        idx = torch.arange(T, device=q.device)
        t = (idx[:, None] - idx[None, :]).clamp_min(0).to(torch.float32)
        if self.mode == 1:
            n_keys = (idx + 1).to(torch.float32).log()
            mult = self.logn_s[layer][:, None, None] * n_keys[None, :, None]
            return s * mult
        if self.mode == 2 or self.mode == 5 or self.mode == 6:
            lt = torch.log1p(t / self.tau)
            a = torch.sqrt(1.0 + 2.0 * lt)
            m = -2.0 * lt
            if self.mode == 2:
                return s * a + m
            if self.mode == 5:
                return s + m
            return s * a
        if self.mode == 7:
            tau = self.log_tau[layer].exp()
            lt = torch.log1p(t[None, :, :] / tau[:, None, None])
            return s * torch.sqrt(1.0 + 2.0 * lt) - 2.0 * lt
        if self.mode == 3:
            return s - self.alibi_slope[:, None, None] * t[None, :, :]
        if self.mode == 4:
            return s.masked_fill(t >= float(self.window), float("-inf"))
        return s


class Block(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.attn_qkv = nn.Linear(d, 3 * d, bias=False)
        self.attn_out = nn.Linear(d, d, bias=False)
        self.mlp_in = nn.Linear(d, 4 * d, bias=False)
        self.mlp_out = nn.Linear(4 * d, d, bias=False)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig, attn_logits: AttentionLogits) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg.d_model) for _ in range(cfg.n_layers)])
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.attn_logits = attn_logits
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=1.0)
        for blk in self.blocks:
            for lin in (blk.attn_qkv, blk.mlp_in):
                bound = math.sqrt(3.0) * 0.5 / math.sqrt(lin.in_features)
                lin.weight.uniform_(-bound, bound)
            blk.attn_out.weight.zero_()
            blk.mlp_out.weight.zero_()
        self.lm_head.weight.zero_()

    def trunk_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().float().cpu().clone() for k, v in self.state_dict().items() if not k.startswith("attn_logits.")}

    def hidden(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        H = self.cfg.n_heads
        Dh = self.cfg.head_dim
        x = rms_norm(self.tok_emb(idx))
        future = torch.ones(T, T, dtype=torch.bool, device=idx.device).triu(1)
        for layer, blk in enumerate(self.blocks):
            h = rms_norm(x)
            qkv = blk.attn_qkv(h).view(B, T, 3, H, Dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            logits = self.attn_logits(q, k, layer)
            att = torch.softmax(logits.float().masked_fill(future, float("-inf")), dim=-1)
            y = torch.matmul(att.to(v.dtype), v).transpose(1, 2).reshape(B, T, H * Dh)
            x = x + blk.attn_out(y)
            h = rms_norm(x)
            x = x + blk.mlp_out(F.relu(blk.mlp_in(h)).square())
        return rms_norm(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.hidden(idx))


def make_attention(name: str, cfg: GPTConfig, tau: float = 10.0, rope_fraction: float = 0.5, window: int = 10, train_len: int = 256, pos_scale: float = PAPER_TRAIN_LEN / 256) -> AttentionLogits:
    if name not in VARIANTS:
        raise ValueError(f"unknown attention variant {name}; choose from {sorted(VARIANTS)}")
    spec = VARIANTS[name]
    return AttentionLogits(
        cfg.n_layers, cfg.n_heads, cfg.head_dim,
        mode=spec["mode"], rope=spec["rope"], tau=tau, rope_fraction=rope_fraction,
        window=window, train_len=train_len, pos_scale=pos_scale,
    )
