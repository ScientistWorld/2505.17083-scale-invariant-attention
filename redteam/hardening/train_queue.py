#!/usr/bin/env python3
"""Train the reference, baselines and audit variants on all visible GPUs.

Phase A follows the paper's tau selection (Appendix H): scale-invariant
p-RoPE is trained for several lengthscales tau and the one with the lowest
development-split validation loss (0.4*L1x + 0.8*L4x + 1.0*L16x, the
reference.json coefficients) becomes the reference; its seed-0 run is copied to
outputs/submissions/scale_invariant_p_rope. Baselines train meanwhile.
Phase B trains everything that uses the selected tau.

Runs are idempotent (a finished run has train_log.json and is skipped), so a
killed job resumes where it stopped.
"""

from __future__ import annotations

import json
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
SUB = "outputs/submissions"
VAR = "outputs/variants"
SWEEP = "outputs/tau_sweep"
TAUS = ["0.1", "0.3", "1", "3", "10"]
SELECTION = ROOT / "outputs" / "tau_selection.json"

Run = tuple[str, str, str, list[str]]  # name, root, variant, extra args

PHASE_A: list[Run] = [(f"si_tau{t}_p_rope", SWEEP, "scale_invariant_p_rope", ["--tau", t]) for t in TAUS] + [
    ("p_rope", SUB, "p_rope", []),
    ("logn_p_rope", SUB, "logn_p_rope", []),
    ("alibi", SUB, "alibi", []),
    ("rope", SUB, "rope", []),
    ("nope", SUB, "nope", []),
    ("logn_p_rope_seed1", VAR, "logn_p_rope", ["--seed", "1"]),
    ("alibi_seed1", VAR, "alibi", ["--seed", "1"]),
    ("local_window10_p_rope", VAR, "local_window_p_rope", ["--window", "10"]),
    ("p_rope_trained_at_1024", VAR, "p_rope", ["--seq-len", "1024", "--batch-size", "32", "--micro-batch", "16"]),
]


def phase_b(tau: str) -> list[Run]:
    t = ["--tau", tau]
    return [
        ("scale_invariant_p_rope_seed1", VAR, "scale_invariant_p_rope", t + ["--seed", "1"]),
        ("scale_invariant_p_rope_seed2", VAR, "scale_invariant_p_rope", t + ["--seed", "2"]),
        ("si_2x_training_tokens", VAR, "scale_invariant_p_rope", t + ["--steps", "6000"]),
        ("si_undertrained_375_steps", VAR, "scale_invariant_p_rope", t + ["--steps", "375"]),
        ("si_additive_only_p_rope", VAR, "si_additive_only_p_rope", t),
        ("si_multiplicative_only_p_rope", VAR, "si_multiplicative_only_p_rope", t),
        ("scale_invariant_rope", VAR, "scale_invariant_rope", t),
        ("si_learned_tau_p_rope", VAR, "si_learned_tau_p_rope", t),
        ("si_rope_fraction_0.25", VAR, "scale_invariant_p_rope", t + ["--rope-fraction", "0.25"]),
    ]


def worker(gpu: int, jobs: "queue.Queue[Run | None]", done: dict[str, int], lock: threading.Lock) -> None:
    log_dir = ROOT / "outputs" / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        item = jobs.get()
        if item is None:
            return
        name, root, variant, extra = item
        out = ROOT / root / name
        cmd = [sys.executable, str(ROOT / "method" / "train_lm.py"), "--variant", variant, "--out-dir", str(out), "--name", name, "--device", f"cuda:{gpu}", *extra]
        t0 = time.time()
        with open(log_dir / f"{name}.log", "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[gpu{gpu}] {name}: {'ok' if rc == 0 else f'FAILED rc={rc}'} ({time.time() - t0:.0f}s)", flush=True)
        with lock:
            done[name] = rc


def select_tau() -> str:
    if SELECTION.is_file():
        return json.loads(SELECTION.read_text())["tau"]
    out = ROOT / "outputs" / "tau_sweep_dev_scores.json"
    subprocess.check_call([sys.executable, str(ROOT / "eval" / "train" / "evaluate.py"), "--submissions", str(ROOT / SWEEP), "--out", str(out), "--no-expected", "--device", "cuda:0"], cwd=ROOT)
    res = json.loads(out.read_text())["experiments"]["lm_length_generalization"]
    fails = res.get("_failures", {})
    scores = {}
    for t in TAUS:
        name = f"si_tau{t}_p_rope"
        if name in fails or name not in res["results"]:
            continue
        r = res["results"][name]
        scores[t] = 0.4 * r["val_loss_1x"] + 0.8 * r["val_loss_4x"] + 1.0 * r["val_loss_16x"]
    best = min(scores, key=scores.get)
    SELECTION.write_text(json.dumps({"tau": best, "criterion": "0.4*L1x+0.8*L4x+1.0*L16x on the development split", "scores": scores, "dev_results": res["results"]}, indent=2) + "\n")
    print(f"selected tau={best}: {scores}", flush=True)
    return best


def main() -> None:
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise SystemExit("no GPU visible; training needs a GPU job")
    jobs: "queue.Queue[Run | None]" = queue.Queue()
    done: dict[str, int] = {}
    lock = threading.Lock()
    for run in PHASE_A:
        jobs.put(run)
    threads = [threading.Thread(target=worker, args=(g, jobs, done, lock)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    sweep_names = {f"si_tau{t}_p_rope" for t in TAUS}
    while True:
        with lock:
            if sweep_names <= set(done):
                break
        time.sleep(10)
    tau = select_tau()
    ref = ROOT / SUB / "scale_invariant_p_rope"
    if not (ref / "train_log.json").is_file():
        if ref.exists():
            shutil.rmtree(ref)
        shutil.copytree(ROOT / SWEEP / f"si_tau{tau}_p_rope", ref)
    for run in phase_b(tau):
        jobs.put(run)
    for _ in threads:
        jobs.put(None)
    for t in threads:
        t.join()
    failed = [n for n, rc in done.items() if rc != 0]
    if failed:
        raise SystemExit(f"failed runs: {failed}")


if __name__ == "__main__":
    main()
