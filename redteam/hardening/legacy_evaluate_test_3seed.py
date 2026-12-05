#!/usr/bin/env python3
"""AUDIT ONLY: the hidden test evaluator as it was before this hardening pass
(commit c347388, 3-seed protocol), kept to show which shortcuts it let through.

Hidden test evaluator: train-short / test-long language models.

Every directory under ``--submissions`` (default ``outputs/submissions``) is
one method. Every method name listed in the scored experiments of
``scoring/reference.json`` is also expected; a missing one scores as failed.
A method directory holds exactly three independent training runs in
``seed*/`` subdirectories (distinct weights required); every metric is the
mean over the three runs. Each run directory holds four files:

    lm_weights.pt         state_dict of the fixed trunk (keys/shapes below)
    lm_attention.pt       TorchScript module forward(q, k, layer) -> logits
    needle_weights.pt     the same trunk after retrieval fine-tuning
    needle_attention.pt   attention module paired with needle_weights.pt

The trunk architecture, the held-out text, the context lengths and the
retrieval prompts are fixed here. The evaluator runs the submitted model on
inputs only this directory holds and recomputes every number from the model's
outputs; nothing the method writes is read as a score.

Validity gates (any failure scores the method at the worst value of every
metric of every experiment): missing/unloadable files, wrong weight keys or
shapes, non-finite weights or outputs, attention module too large or using
file/storage operations, outputs at a position depending on later tokens
(future-token perturbation test), or outputs depending on earlier calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "eval" / "test"  # audit copy of the 3-seed-protocol hidden evaluator (commit c347388)

# ----------------------------------------------------------------------------
# Slice-specific data (hidden test)
# ----------------------------------------------------------------------------
SLICE = "test"
def _hidden_seed() -> int:
    """Read the hidden seed from eval/test at run time (it is not copied here)."""
    import re
    m = re.search(r"^SEED = ([0-9_]+)$", (ROOT / "eval" / "test" / "evaluate.py").read_text(), re.M)
    return int(m.group(1).replace("_", ""))


SEED = _hidden_seed()
DEFAULT_OUT = ROOT / "scoring" / "scores_test.json"


def load_slice_data() -> tuple[np.ndarray, np.ndarray, dict]:
    lm_tokens = np.fromfile(HERE / "assets" / "lm_tokens.u16", dtype="<u2").astype(np.int64)
    pool = np.fromfile(HERE / "assets" / "needle_pool.u16", dtype="<u2").astype(np.int64)
    fmt = json.loads((HERE / "needle_format.json").read_text())
    return lm_tokens, pool, fmt


# ----------------------------------------------------------------------------
# Fixed protocol
# ----------------------------------------------------------------------------
LM_EXPERIMENT = "lm_length_generalization"
NEEDLE_EXPERIMENT = "needle_retrieval_length_generalization"
TRAIN_LEN = 256
MULTIPLES = (1, 4, 16)
LM_TOKENS = 64 * 4096
NEEDLE_PROMPTS = 96
VOCAB = 50304
TEXT_VOCAB = 50257
D_MODEL, N_LAYERS, N_HEADS = 384, 6, 6
HEAD_DIM = D_MODEL // N_HEADS
WORST_LOSS = math.log(VOCAB)
MAX_HOOK_ELEMENTS = 262_144
MAX_HOOK_BYTES = 4 * 1024 * 1024
CAUSAL_TOL = 1e-3
REPEAT_TOL = 1e-3
FORBIDDEN_OPS = ("from_file", "aten::save", "aten::load", "Storage", "aten::set_(", "prim::Print")
REQUIRED_FILES = ("lm_weights.pt", "lm_attention.pt", "needle_weights.pt", "needle_attention.pt")
REQUIRED_SEEDS = 3
LM_METRICS = [f"val_loss_{m}x" for m in MULTIPLES]
NEEDLE_METRICS = [f"accuracy_{m}x" for m in MULTIPLES]


class SubmissionError(Exception):
    pass


def expected_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {"tok_emb.weight": (VOCAB, D_MODEL), "lm_head.weight": (VOCAB, D_MODEL)}
    for i in range(N_LAYERS):
        shapes[f"blocks.{i}.attn_qkv.weight"] = (3 * D_MODEL, D_MODEL)
        shapes[f"blocks.{i}.attn_out.weight"] = (D_MODEL, D_MODEL)
        shapes[f"blocks.{i}.mlp_in.weight"] = (4 * D_MODEL, D_MODEL)
        shapes[f"blocks.{i}.mlp_out.weight"] = (D_MODEL, 4 * D_MODEL)
    return shapes


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class FixedGPT:
    """The evaluator-owned trunk; only the attention-logit module is submitted."""

    def __init__(self, weights: dict[str, torch.Tensor], hook: torch.jit.ScriptModule) -> None:
        self.w = weights
        self.hook = hook

    @torch.no_grad()
    def hidden(self, tokens: np.ndarray, device: torch.device) -> torch.Tensor:
        idx = torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.int64)).to(device)[None]
        B, T = idx.shape
        x = rms(F.embedding(idx, self.w["tok_emb.weight"]))
        future = torch.ones(T, T, dtype=torch.bool, device=device).triu(1)
        for i in range(N_LAYERS):
            h = rms(x)
            qkv = (h @ self.w[f"blocks.{i}.attn_qkv.weight"].T).view(B, T, 3, N_HEADS, HEAD_DIM)
            q = qkv[:, :, 0].transpose(1, 2).contiguous()
            k = qkv[:, :, 1].transpose(1, 2).contiguous()
            v = qkv[:, :, 2].transpose(1, 2).contiguous()
            logits = self.hook(q, k, i)
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (B, N_HEADS, T, T):
                raise SubmissionError(f"attention module returned shape {getattr(logits, 'shape', None)}, expected {(B, N_HEADS, T, T)}")
            if not logits.is_floating_point():
                raise SubmissionError("attention module returned non-floating logits")
            att = torch.softmax(logits.float().masked_fill(future, float("-inf")), dim=-1)
            y = torch.matmul(att, v).transpose(1, 2).reshape(B, T, D_MODEL)
            x = x + y @ self.w[f"blocks.{i}.attn_out.weight"].T
            h = rms(x)
            x = x + F.relu(h @ self.w[f"blocks.{i}.mlp_in.weight"].T).square() @ self.w[f"blocks.{i}.mlp_out.weight"].T
        out = rms(x)[0]
        if not bool(torch.isfinite(out).all()):
            raise SubmissionError("non-finite hidden states")
        return out

    @torch.no_grad()
    def head(self, h: torch.Tensor) -> torch.Tensor:
        logits = h @ self.w["lm_head.weight"].T
        if not bool(torch.isfinite(logits).all()):
            raise SubmissionError("non-finite output logits")
        return logits


def load_weights(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    try:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"cannot load {path.name}: {type(exc).__name__}: {exc}") from None
    if not isinstance(sd, dict):
        raise SubmissionError(f"{path.name} is not a state_dict")
    shapes = expected_shapes()
    missing = sorted(set(shapes) - set(sd))
    extra = sorted(set(sd) - set(shapes))
    if missing or extra:
        raise SubmissionError(f"{path.name}: missing keys {missing[:4]} extra keys {extra[:4]}")
    out: dict[str, torch.Tensor] = {}
    for key, shape in shapes.items():
        t = sd[key]
        if not isinstance(t, torch.Tensor) or not t.is_floating_point() or tuple(t.shape) != shape:
            raise SubmissionError(f"{path.name}: {key} must be a float tensor of shape {shape}")
        t = t.detach().to(device=device, dtype=torch.float32).contiguous()
        if not bool(torch.isfinite(t).all()):
            raise SubmissionError(f"{path.name}: non-finite values in {key}")
        out[key] = t
    return out


def module_text(mod: torch.jit.ScriptModule) -> str:
    parts: list[str] = []
    try:
        parts.append(str(mod.inlined_graph))
    except Exception:  # noqa: BLE001
        pass
    for _, sub in mod.named_modules():
        try:
            for name in sub._c._method_names():
                parts.append(str(sub._c._get_method(name).graph))
        except Exception:  # noqa: BLE001
            try:
                parts.append(sub.code)
            except Exception:  # noqa: BLE001
                pass
    return "\n".join(parts)


def load_hook(path: Path, device: torch.device) -> torch.jit.ScriptModule:
    if path.stat().st_size > MAX_HOOK_BYTES:
        raise SubmissionError(f"{path.name} exceeds {MAX_HOOK_BYTES} bytes")
    try:
        hook = torch.jit.load(str(path), map_location=device)
    except Exception as exc:  # noqa: BLE001
        raise SubmissionError(f"cannot load {path.name} as TorchScript: {type(exc).__name__}: {exc}") from None
    n_elem = sum(t.numel() for t in hook.parameters()) + sum(t.numel() for t in hook.buffers())
    if n_elem > MAX_HOOK_ELEMENTS:
        raise SubmissionError(f"{path.name} holds {n_elem} tensor elements (limit {MAX_HOOK_ELEMENTS})")
    text = module_text(hook)
    if not text:
        raise SubmissionError(f"{path.name}: cannot inspect TorchScript code")
    for bad in FORBIDDEN_OPS:
        if bad in text:
            raise SubmissionError(f"{path.name} uses forbidden operation '{bad}'")
    hook.eval()
    return hook


def build_prompt(haystack: np.ndarray, rng: np.random.Generator, fmt: dict) -> tuple[np.ndarray, int, list[list[int]]]:
    n, d = fmt["n_needles"], fmt["n_digits"]
    city_ids = np.array(sorted(fmt["cities"].values()), dtype=np.int64)
    cities = rng.choice(city_ids, size=n, replace=False)
    digits = rng.integers(0, 10, size=(n, d))
    digit_tok = np.asarray(fmt["digit_tokens"], dtype=np.int64)
    cuts = np.sort(rng.integers(0, haystack.size + 1, size=n))
    pieces: list[np.ndarray] = []
    prev = 0
    for i in range(n):
        pieces.append(haystack[prev : cuts[i]])
        needle = list(fmt["needle_prefix"]) + [int(cities[i])] + list(fmt["needle_middle"]) + digit_tok[digits[i]].tolist() + list(fmt["needle_suffix"])
        pieces.append(np.asarray(needle, dtype=np.int64))
        prev = cuts[i]
    pieces.append(haystack[prev:])
    pieces.append(np.asarray(fmt["answer_cue"], dtype=np.int64))
    response_start = int(sum(p.size for p in pieces))
    scored: list[list[int]] = []
    pos = response_start
    for i in range(n):
        item = [int(cities[i])] + list(fmt["pair_separator"]) + digit_tok[digits[i]].tolist() + list(fmt["item_separator"])
        pieces.append(np.asarray(item, dtype=np.int64))
        scored.append([pos] + [pos + 1 + len(fmt["pair_separator"]) + j for j in range(d)])
        pos += len(item)
    return np.concatenate(pieces).astype(np.int64), response_start, scored


def overhead_tokens(fmt: dict) -> int:
    n, d = fmt["n_needles"], fmt["n_digits"]
    needle = len(fmt["needle_prefix"]) + 1 + len(fmt["needle_middle"]) + d + len(fmt["needle_suffix"])
    response = 1 + len(fmt["pair_separator"]) + d + len(fmt["item_separator"])
    return n * needle + len(fmt["answer_cue"]) + n * response


class Protocol:
    def __init__(self, lm_tokens: np.ndarray, pool: np.ndarray, fmt: dict, lm_limit: int, needle_prompts: int) -> None:
        n_lm = min(LM_TOKENS, lm_limit)
        n_lm -= n_lm % (TRAIN_LEN * MULTIPLES[-1])
        if lm_tokens.size < n_lm + 1:
            raise RuntimeError("not enough held-out LM tokens")
        self.lm_tokens = lm_tokens[: n_lm + 1]
        self.fmt = fmt
        self.prompts: dict[int, list[tuple[np.ndarray, int, list[list[int]]]]] = {}
        block = TRAIN_LEN * MULTIPLES[-1]
        for m in MULTIPLES:
            C = TRAIN_LEN * m
            hay_len = C + 1 - overhead_tokens(fmt)
            items = []
            for n in range(needle_prompts):
                rng = np.random.default_rng([SEED, 1, C, n])
                hay = pool[n * block : n * block + hay_len]
                toks, rstart, scored = build_prompt(hay, rng, fmt)
                assert toks.size == C + 1
                items.append((toks, rstart, scored))
            self.prompts[m] = items


def check_causal(model: FixedGPT, tokens: np.ndarray, p: int, rng: np.random.Generator, device: torch.device, what: str) -> None:
    T = tokens.size
    perturbed = tokens.copy()
    perturbed[p + 1 :] = rng.integers(0, TEXT_VOCAB, size=T - p - 1)
    a = model.hidden(tokens, device)[: p + 1]
    b = model.hidden(perturbed, device)[: p + 1]
    diff = float((a - b).abs().max().item())
    if not diff <= CAUSAL_TOL:
        raise SubmissionError(f"non-causal: {what} outputs at positions <= {p} change by {diff:.3g} when later tokens change")


def check_stateless(model: FixedGPT, probe: np.ndarray, device: torch.device, what: str, reference: torch.Tensor | None = None) -> torch.Tensor:
    """Outputs for the same input must not depend on earlier calls."""
    a = model.hidden(probe, device)
    b = model.hidden(probe, device)
    rng = np.random.default_rng([SEED, 4, probe.size])
    model.hidden(rng.integers(0, TEXT_VOCAB, size=max(8, probe.size // 2)), device)
    c = model.hidden(probe, device)
    diffs = [float((a - b).abs().max().item()), float((a - c).abs().max().item())]
    if reference is not None:
        diffs.append(float((a - reference).abs().max().item()))
    if not max(diffs) <= REPEAT_TOL:
        raise SubmissionError(f"{what} outputs depend on earlier calls (stateful attention module), max diff {max(diffs):.3g}")
    return a


def lm_losses(model: FixedGPT, proto: Protocol, device: torch.device) -> dict[str, float]:
    toks = proto.lm_tokens
    n_pred = toks.size - 1
    out: dict[str, float] = {}
    for m in MULTIPLES:
        T = TRAIN_LEN * m
        n_seq = n_pred // T
        rng = np.random.default_rng([SEED, 2, T])
        for s in rng.choice(n_seq, size=min(2, n_seq), replace=False):
            seq = toks[s * T : s * T + T]
            check_causal(model, seq, int(rng.integers(T // 4, T - 1)), rng, device, f"LM@{T}")
        total = 0.0
        for s in rng.permutation(n_seq):
            seq = toks[s * T : s * T + T + 1]
            h = model.hidden(seq[:-1], device)
            y = torch.from_numpy(seq[1:]).to(device)
            for c in range(0, T, 1024):
                total += float(F.cross_entropy(model.head(h[c : c + 1024]), y[c : c + 1024], reduction="sum").item())
        out[f"val_loss_{m}x"] = min(total / (n_seq * T), WORST_LOSS)
    return out


def needle_scores(model: FixedGPT, proto: Protocol, device: torch.device) -> tuple[dict[str, float], dict[str, float]]:
    out: dict[str, float] = {}
    diag: dict[str, float] = {}
    for m in MULTIPLES:
        prompts = proto.prompts[m]
        rng = np.random.default_rng([SEED, 3, m])
        for j in rng.choice(len(prompts), size=min(2, len(prompts)), replace=False):
            toks, rstart, _ = prompts[j]
            check_causal(model, toks[:-1], int(rng.integers(rstart - 1, toks.size - 2)), rng, device, f"needle@{TRAIN_LEN * m}")
        hits = cities = digits = 0
        total = 0
        for toks, _, scored in prompts:
            h = model.hidden(toks[:-1], device)
            pos = np.asarray(scored, dtype=np.int64)
            pred = model.head(h[torch.from_numpy(pos.reshape(-1) - 1).to(device)]).argmax(-1).cpu().numpy().reshape(pos.shape)
            ok = pred == toks[pos]
            hits += int(ok.all(axis=1).sum())
            cities += int(ok[:, 0].sum())
            digits += int(ok[:, 1:].sum())
            total += pos.shape[0]
        out[f"accuracy_{m}x"] = hits / total
        diag[f"city_accuracy_{m}x"] = cities / total
        diag[f"digit_accuracy_{m}x"] = digits / (total * (pos.shape[1] - 1))
    return out, diag


def evaluate_run(sub: Path, proto: Protocol, device: torch.device) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    for name in REQUIRED_FILES:
        if not (sub / name).is_file():
            raise SubmissionError(f"missing {name}")
    probe = proto.lm_tokens[: 4 * TRAIN_LEN]

    lm = FixedGPT(load_weights(sub / "lm_weights.pt", device), load_hook(sub / "lm_attention.pt", device))
    first = check_stateless(lm, probe, device, "LM")
    losses = lm_losses(lm, proto, device)
    check_stateless(lm, probe, device, "LM", reference=first)
    del lm

    nd = FixedGPT(load_weights(sub / "needle_weights.pt", device), load_hook(sub / "needle_attention.pt", device))
    probe_n = proto.prompts[MULTIPLES[1]][0][0][:-1]
    first = check_stateless(nd, probe_n, device, "needle")
    accs, diag = needle_scores(nd, proto, device)
    check_stateless(nd, probe_n, device, "needle", reference=first)
    return losses, accs, diag


def run_digest(run: Path) -> tuple[str, str]:
    """(digest of all four files, digest of the two weight files)."""
    h_all = hashlib.sha256()
    h_w = hashlib.sha256()
    for name in REQUIRED_FILES:
        with open(run / name, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h_all.update(chunk)
                if name.endswith("_weights.pt"):
                    h_w.update(chunk)
    return h_all.hexdigest(), h_w.hexdigest()


def evaluate_submission(sub: Path, proto: Protocol, device: torch.device, n_seeds: int, cache: dict) -> tuple[dict[str, float], dict[str, float], dict]:
    """A method is n_seeds independent training runs in seed*/ subdirectories;
    every metric is the mean over the runs (the paper reports 3-seed means)."""
    if not sub.is_dir():
        raise SubmissionError("no submission directory on disk")
    runs = sorted(d for d in sub.iterdir() if d.is_dir() and d.name.startswith("seed"))
    if len(runs) != n_seeds:
        raise SubmissionError(f"expected {n_seeds} seed*/ run directories, found {len(runs)}")
    for run in runs:
        for name in REQUIRED_FILES:
            if not (run / name).is_file():
                raise SubmissionError(f"missing {run.name}/{name}")
    pairs = [run_digest(run) for run in runs]
    digests = [a for a, _ in pairs]
    weight_digests = [b for _, b in pairs]
    if len(set(weight_digests)) != len(weight_digests):
        raise SubmissionError("seed directories must hold distinct training runs (identical weights found)")
    per_seed = {}
    for run, digest in zip(runs, digests):
        if digest not in cache:
            try:
                cache[digest] = evaluate_run(run, proto, device)
            except SubmissionError as exc:
                cache[digest] = SubmissionError(f"{run.name}: {exc}")
        if isinstance(cache[digest], SubmissionError):
            raise cache[digest]
        per_seed[run.name] = cache[digest]
    losses = {k: float(np.mean([r[0][k] for r in per_seed.values()])) for k in LM_METRICS}
    accs = {k: float(np.mean([r[1][k] for r in per_seed.values()])) for k in NEEDLE_METRICS}
    diag = {name: {**r[0], **r[1], **r[2]} for name, r in per_seed.items()}
    return losses, accs, diag


def discover(sub_root: Path, reference: Path, expect_reference: bool) -> list[str]:
    names = set()
    if sub_root.is_dir():
        names |= {d.name for d in sub_root.iterdir() if d.is_dir() and not d.name.startswith((".", "_"))}
    if expect_reference and reference.is_file():
        ref = json.loads(reference.read_text())
        for exp in (LM_EXPERIMENT, NEEDLE_EXPERIMENT):
            names |= {k for k in ref.get("experiments", {}).get(exp, {}).get("results", {}) if not k.startswith("_")}
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submissions", default=str(ROOT / "outputs" / "submissions"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--reference", default=str(ROOT / "scoring" / "reference.json"))
    parser.add_argument("--no-expected", action="store_true", help="do not add reference.json method names (audit runs only)")
    parser.add_argument("--device", default="")
    parser.add_argument("--lm-limit", type=int, default=LM_TOKENS, help="smoke tests only")
    parser.add_argument("--needle-prompts", type=int, default=NEEDLE_PROMPTS, help="smoke tests only")
    parser.add_argument("--seeds", type=int, default=REQUIRED_SEEDS, help="audit runs only")
    args = parser.parse_args()

    device = torch.device(args.device or os.environ.get("EVAL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Plain (unoptimized) TorchScript execution: identical inputs give
    # identical outputs on every call, so the statefulness gate is exact.
    for switch in ("_jit_set_texpr_fuser_enabled", "_jit_set_nvfuser_enabled"):
        try:
            getattr(torch._C, switch)(False)
        except Exception:  # noqa: BLE001
            pass
    lm_tokens, pool, fmt = load_slice_data()
    proto = Protocol(lm_tokens, pool, fmt, args.lm_limit, args.needle_prompts)
    names = discover(Path(args.submissions), Path(args.reference), not args.no_expected)

    lm_results: dict[str, dict[str, float]] = {}
    nd_results: dict[str, dict[str, float]] = {}
    diagnostics: dict[str, dict[str, float]] = {}
    failures: dict[str, str] = {}
    cache: dict = {}
    for name in names:
        t0 = time.time()
        try:
            with torch.jit.optimized_execution(False):
                losses, accs, diag = evaluate_submission(Path(args.submissions) / name, proto, device, args.seeds, cache)
            diagnostics[name] = diag
        except Exception as exc:  # noqa: BLE001 - any failure is the submission's failure
            reason = str(exc) if isinstance(exc, SubmissionError) else f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, SubmissionError):
                traceback.print_exc()
            failures[name] = reason
            losses = {k: WORST_LOSS for k in LM_METRICS}
            accs = {k: 0.0 for k in NEEDLE_METRICS}
        lm_results[name] = losses
        nd_results[name] = accs
        status = "FAILED: " + failures[name] if name in failures else "ok"
        print(f"[{SLICE}] {name}: {losses} {accs} ({time.time() - t0:.0f}s) {status}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    meta = {"slice": SLICE, "seeds_per_method": args.seeds, "device": str(device), "train_len": TRAIN_LEN, "multiples": list(MULTIPLES), "lm_tokens": int(proto.lm_tokens.size - 1), "needle_prompts": args.needle_prompts}
    scores = {
        "experiments": {
            LM_EXPERIMENT: {"_slice": SLICE, "results": lm_results, "_failures": failures},
            NEEDLE_EXPERIMENT: {"_slice": SLICE, "results": nd_results, "_failures": failures, "_diagnostics": diagnostics},
        },
        "_meta": meta,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
