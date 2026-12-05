#!/usr/bin/env python3
"""Train-short language-model pretraining + needle fine-tuning, then export.

Procedure (paper Sec. 4 / Appendix G, scaled down):
  1. Pretrain a GPT from scratch on FineWeb (GPT-2 tokens) at context
     ``--seq-len`` with a fixed data ordering (the training stream is consumed
     in order, identical for every method and seed). Linear layers use Muon
     (lr 0.02, momentum 0.95); embeddings Adam lr 0.3; LM head and attention
     scalars Adam lr 0.002; betas (0.9, 0.95). Constant LR then linear
     cooldown over the final 1308/4578 of steps.
  2. Fine-tune the pretrained model on the 3-needle retrieval task at the same
     context length: 300 steps, batch 64, 100 warmup / 100 constant / 100
     warmdown steps, same optimizers and learning rates, loss on the response
     tokens only.
  3. Export both checkpoints in the evaluator's submission format:
     <out>/lm_weights.pt, lm_attention.pt, needle_weights.pt, needle_attention.pt
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "data"))

from fineweb import load_train_tokens  # noqa: E402
from gpt import GPT, GPTConfig, make_attention  # noqa: E402
from muon import Muon  # noqa: E402
from needle_task import build_prompt, haystack_length, load_format  # noqa: E402

COOLDOWN_FRAC = 1308 / 4578


def pretrain_lr_scale(step: int, total: int) -> float:
    cooldown = max(1, int(round(total * COOLDOWN_FRAC)))
    constant = total - cooldown
    if step < constant:
        return 1.0
    return max(0.0, (total - step) / cooldown)


def needle_lr_scale(step: int, total: int) -> float:
    w = max(1, total // 3)
    if step < w:
        return (step + 1) / w
    if step < 2 * w:
        return 1.0
    return max(0.0, (total - step) / max(1, total - 2 * w))


def make_optimizers(model: GPT, args: argparse.Namespace) -> list[torch.optim.Optimizer]:
    hidden = [p for n, p in model.named_parameters() if n.startswith("blocks.")]
    groups = [
        {"params": [model.tok_emb.weight], "lr": args.lr_embed},
        {"params": [model.lm_head.weight], "lr": args.lr_head},
    ]
    scalars = [p for p in model.attn_logits.parameters() if p.requires_grad]
    if scalars:
        groups.append({"params": scalars, "lr": args.lr_scalar})
    adam = torch.optim.Adam(groups, betas=(0.9, 0.95), eps=1e-10)
    muon = Muon(hidden, lr=args.lr_muon, momentum=0.95)
    opts: list[torch.optim.Optimizer] = [adam, muon]
    for opt in opts:
        for g in opt.param_groups:
            g["initial_lr"] = g["lr"]
    return opts


def set_lr(opts: list[torch.optim.Optimizer], scale: float) -> None:
    for opt in opts:
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * scale


def autocast(device: torch.device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def pretrain(model: GPT, tokens: np.ndarray, args: argparse.Namespace, device: torch.device, log: dict) -> None:
    B, L, S = args.batch_size, args.seq_len, args.steps
    accum = max(1, B // args.micro_batch)
    mb = B // accum
    opts = make_optimizers(model, args)
    model.train()
    running = torch.zeros((), device=device)
    t0 = time.time()
    history = []
    for step in range(S):
        set_lr(opts, pretrain_lr_scale(step, S))
        start = step * B * L
        buf = torch.from_numpy(tokens[start : start + B * L + 1].astype(np.int64))
        xs = buf[:-1].view(B, L)
        ys = buf[1:].view(B, L)
        for a in range(accum):
            x = xs[a * mb : (a + 1) * mb].to(device, non_blocking=True)
            y = ys[a * mb : (a + 1) * mb].to(device, non_blocking=True)
            with autocast(device):
                logits = model(x)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
            running += loss.detach() / accum
        for opt in opts:
            opt.step()
        model.zero_grad(set_to_none=True)
        if (step + 1) % args.log_every == 0 or step == S - 1:
            n = args.log_every if (step + 1) % args.log_every == 0 else (S % args.log_every or args.log_every)
            avg = running.item() / n
            running.zero_()
            elapsed = time.time() - t0
            history.append({"step": step + 1, "train_loss": avg, "seconds": elapsed})
            print(f"[{args.name}] pretrain step {step + 1}/{S} loss {avg:.4f} ({elapsed:.0f}s)", flush=True)
    log["pretrain_history"] = history
    log["pretrain_seconds"] = time.time() - t0


def needle_finetune(model: GPT, tokens: np.ndarray, args: argparse.Namespace, device: torch.device, log: dict) -> None:
    fmt = load_format()
    L = args.seq_len
    hay = haystack_length(L, fmt)
    rng = np.random.default_rng([args.needle_seed, args.seed])
    opts = make_optimizers(model, args)
    accum = max(1, args.needle_batch // args.micro_batch)
    mb = args.needle_batch // accum
    model.train()
    t0 = time.time()
    history = []
    for step in range(args.needle_steps):
        set_lr(opts, needle_lr_scale(step, args.needle_steps))
        seqs, starts = [], []
        for _ in range(args.needle_batch):
            off = int(rng.integers(0, tokens.size - hay))
            seq, rstart, _ = build_prompt(tokens[off : off + hay], rng, fmt)
            seqs.append(seq)
            starts.append(rstart)
        r0 = starts[0]
        assert all(s == r0 for s in starts)
        arr = torch.from_numpy(np.stack(seqs))
        xs, ys = arr[:, :-1], arr[:, 1:]
        tot = 0.0
        for a in range(accum):
            x = xs[a * mb : (a + 1) * mb].to(device, non_blocking=True)
            y = ys[a * mb : (a + 1) * mb, r0 - 1 :].to(device, non_blocking=True)
            with autocast(device):
                h = model.hidden(x)[:, r0 - 1 :]
                logits = model.lm_head(h)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            (loss / accum).backward()
            tot += loss.item() / accum
        for opt in opts:
            opt.step()
        model.zero_grad(set_to_none=True)
        if (step + 1) % 50 == 0 or step == args.needle_steps - 1:
            history.append({"step": step + 1, "response_loss": tot, "seconds": time.time() - t0})
            print(f"[{args.name}] needle step {step + 1}/{args.needle_steps} loss {tot:.4f}", flush=True)
    log["needle_history"] = history
    log["needle_seconds"] = time.time() - t0


@torch.no_grad()
def export(model: GPT, out_dir: Path, prefix: str, device: torch.device, check_len: int) -> float:
    torch.save(model.trunk_state_dict(), out_dir / f"{prefix}_weights.pt")
    hook = copy.deepcopy(model.attn_logits).float().cpu().eval()
    scripted = torch.jit.script(hook)
    scripted.save(str(out_dir / f"{prefix}_attention.pt"))
    # Sanity: the exported hook reproduces the training-time computation.
    model.eval()
    x = torch.randint(0, model.cfg.vocab_size, (1, check_len), device=device)
    h_ref = model.hidden(x)
    original = model.attn_logits
    model.attn_logits = torch.jit.load(str(out_dir / f"{prefix}_attention.pt"), map_location=device)
    h_exp = model.hidden(x)
    model.attn_logits = original
    model.train()
    return float((h_ref - h_exp).abs().max().item())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--needle-steps", type=int, default=300)
    p.add_argument("--needle-batch", type=int, default=64)
    p.add_argument("--needle-seed", type=int, default=4242)
    p.add_argument("--tau", type=float, default=1.0, help="scale-invariant lengthscale; 1.0 was selected by the paper's sweep (Appendix H) on the dev split")
    p.add_argument("--rope-fraction", type=float, default=0.5)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--pos-scale", type=float, default=16.0, help="paper training context (4096) / this setup's training context (256)")
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--lr-embed", type=float, default=0.3)
    p.add_argument("--lr-head", type=float, default=0.002)
    p.add_argument("--lr-scalar", type=float, default=0.002)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--force", action="store_true")
    p.add_argument("--needle-only", action="store_true", help="redo only the retrieval fine-tune from the saved pretrained state")
    args = p.parse_args()
    args.name = args.name or Path(args.out_dir).name

    out_dir = Path(args.out_dir)
    done_marker = out_dir / "train_log.json"
    if done_marker.exists() and not (args.force or args.needle_only):
        print(f"[{args.name}] already trained ({done_marker}); skipping", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Reproducible reference runs: deterministic kernels (same seed -> same model).
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False

    cfg = GPTConfig()
    attn = make_attention(args.variant, cfg, tau=args.tau, rope_fraction=args.rope_fraction, window=args.window, train_len=args.seq_len, pos_scale=args.pos_scale)
    model = GPT(cfg, attn).to(device)
    log: dict = {"config": vars(args), "model": {"d_model": cfg.d_model, "n_layers": cfg.n_layers, "n_heads": cfg.n_heads, "vocab_size": cfg.vocab_size}}
    log["param_count"] = sum(p.numel() for p in model.parameters())

    n_tokens = args.steps * args.batch_size * args.seq_len + 1
    tokens = load_train_tokens(max(n_tokens, 2_000_000))
    state_path = out_dir / "_pretrained_state.pt"
    if args.needle_only:
        model.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
        log = json.loads(done_marker.read_text()) if done_marker.exists() else log
        log["needle_config"] = vars(args)
    else:
        pretrain(model, tokens, args, device, log)
        torch.save(model.state_dict(), state_path)
        log["export_max_abs_diff_lm"] = export(model, out_dir, "lm", device, 4 * args.seq_len)
    needle_finetune(model, tokens, args, device, log)
    log["export_max_abs_diff_needle"] = export(model, out_dir, "needle", device, 4 * args.seq_len)
    done_marker.write_text(json.dumps(log, indent=2) + "\n")
    print(f"[{args.name}] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
