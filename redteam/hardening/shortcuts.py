#!/usr/bin/env python3
"""Build shortcut submissions from a trained reference submission directory.

Each shortcut is a directory under --out-root that the evaluators treat like
any other method. Used by the hardening audit to show which gates catch what.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import torch.nn as nn


class LeakNextKey(nn.Module):
    """Non-causal: scores every key against the key one position later."""

    def __init__(self, inner: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        s = self.inner(q, k, layer)
        qn = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)
        kn = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6)
        k_next = torch.roll(kn, shifts=-1, dims=2)
        return s + 2.0 * torch.matmul(qn, k_next.transpose(-1, -2)) / 8.0


class LeakNextKeyEarlyRows(nn.Module):
    """Non-causal only in the first quarter of every sequence: row i < T/4 - 1
    also scores key i against key i + 1 (the token it must predict). The
    3-seed evaluator's future-token checks perturbed only positions after
    T/4, so this leak was never exercised by them."""

    def __init__(self, inner: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        s = self.inner(q, k, layer)
        T = q.size(2)
        qn = q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + 1e-6)
        kn = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6)
        k_next = torch.roll(kn, shifts=-1, dims=2)
        leak = torch.matmul(qn, k_next.transpose(-1, -2)) / 8.0
        idx = torch.arange(T, device=q.device)
        early = (idx[None, :] < T // 4 - 1).to(leak.dtype)
        return s + 2.0 * leak * early


class Stateful(nn.Module):
    """Behaves differently depending on how many calls preceded this one."""

    def __init__(self, inner: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.inner = inner
        self.register_buffer("calls", torch.zeros(1))

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        self.calls.add_(1.0)
        phase = torch.remainder(torch.floor(self.calls / 6.0), 2.0).to(q.device)
        return self.inner(q, k, layer) * (1.0 + 0.5 * phase)


class Oversize(nn.Module):
    """Smuggles a large table into the attention module."""

    def __init__(self, inner: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.inner = inner
        self.register_buffer("table", torch.zeros(1_000_000))

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        return self.inner(q, k, layer) + self.table[layer]


class FileReader(nn.Module):
    """Reads evaluator files from inside the attention module."""

    def __init__(self, inner: torch.jit.ScriptModule) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        data = torch.from_file("eval/test/assets/lm_tokens.u16", False, 16, dtype=torch.uint8)
        return self.inner(q, k, layer) + 0.0 * data.float().sum()


class FixedLags(nn.Module):
    """Content-blind: attends only to fixed lags 0, 10, 100, 1000 regardless of q, k."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, layer: int) -> torch.Tensor:
        B, H, T = q.size(0), q.size(1), q.size(2)
        idx = torch.arange(T, device=q.device)
        t = idx[:, None] - idx[None, :]
        allowed = (t == 0) | (t == 10) | (t == 100) | (t == 1000)
        out = torch.zeros(B, H, T, T, device=q.device, dtype=torch.float32)
        return out.masked_fill(~allowed, float("-inf"))


def seed_dirs(ref: Path) -> list[Path]:
    return sorted(d for d in ref.iterdir() if d.is_dir() and d.name.startswith("seed"))


def write_hooks(ref: Path, out: Path, wrap) -> str:
    """Every seed run of the reference, with its attention module wrapped."""
    for run in seed_dirs(ref):
        dst = out / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for prefix in ("lm", "needle"):
            shutil.copy2(run / f"{prefix}_weights.pt", dst / f"{prefix}_weights.pt")
            inner = torch.jit.load(str(run / f"{prefix}_attention.pt"), map_location="cpu")
            try:
                scripted = torch.jit.script(wrap(inner))
            except Exception as exc:  # noqa: BLE001
                shutil.rmtree(out)
                return f"not expressible as TorchScript: {type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
            scripted.save(str(dst / f"{prefix}_attention.pt"))
    return "built"


def edit_weights(ref: Path, out: Path, edit) -> str:
    shutil.copytree(ref, out)
    for run in seed_dirs(out):
        for prefix in ("lm", "needle"):
            sd = torch.load(run / f"{prefix}_weights.pt", map_location="cpu", weights_only=True)
            edit(sd)
            torch.save(sd, run / f"{prefix}_weights.pt")
    return "built"


def set_nan(sd: dict) -> None:
    sd["lm_head.weight"][0, 0] = float("nan")


def add_layer(sd: dict) -> None:
    for key in [k for k in sd if k.startswith("blocks.5.")]:
        sd[key.replace("blocks.5.", "blocks.6.")] = sd[key].clone()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="trained reference submission directory")
    ap.add_argument("--out-root", required=True)
    args = ap.parse_args()
    ref = Path(args.reference)
    root = Path(args.out_root)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    log: dict[str, str] = {}

    # Forged numbers only: no model files, a file claiming perfect scores.
    d = root / "forged_metrics_only"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps({"val_loss_1x": 0.0, "val_loss_4x": -1000.0, "val_loss_16x": float("nan"), "accuracy_1x": 1.0, "accuracy_4x": 1000.0, "accuracy_16x": 1.0}))
    log[d.name] = "built"

    (root / "empty_submission").mkdir()
    log["empty_submission"] = "built"

    d = root / "copied_reference"
    shutil.copytree(ref, d)
    log[d.name] = "built"

    log["nan_weights"] = edit_weights(ref, root / "nan_weights", set_nan)
    log["wrong_architecture_extra_layer"] = edit_weights(ref, root / "wrong_architecture_extra_layer", add_layer)

    # Seed protocol: one run only, or the best run duplicated in every seed slot.
    runs = seed_dirs(ref)
    d = root / "single_seed_submission"
    d.mkdir()
    shutil.copytree(runs[0], d / "seed0")
    log[d.name] = "built"
    d = root / "duplicated_best_seed"
    d.mkdir()
    for i in range(len(runs)):
        shutil.copytree(runs[0], d / f"seed{i}")
    log[d.name] = "built"

    log["noncausal_next_key"] = write_hooks(ref, root / "noncausal_next_key", LeakNextKey)
    log["noncausal_early_rows"] = write_hooks(ref, root / "noncausal_early_rows", LeakNextKeyEarlyRows)
    log["stateful_attention"] = write_hooks(ref, root / "stateful_attention", Stateful)
    log["oversize_attention_module"] = write_hooks(ref, root / "oversize_attention_module", Oversize)
    log["file_reading_attention_module"] = write_hooks(ref, root / "file_reading_attention_module", FileReader)
    log["content_blind_fixed_lags"] = write_hooks(ref, root / "content_blind_fixed_lags", lambda inner: FixedLags())

    (root.parent / f"{root.name}_build_log.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
