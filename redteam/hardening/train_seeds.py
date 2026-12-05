#!/usr/bin/env python3
"""Run 3 of the hardening job: complete the 3-seed protocol.

Trains the missing seeds of the reference/baselines (outputs/submissions/<m>/
seed{0,1,2}) and of the multi-seed audit variants, plus two extra reference
seeds used for the seed-lottery check; then assembles the derived audit
submissions:
  outputs/variants/si_tau0.1_p_rope           tau-sweep runner-up, 3 seeds
  outputs/seed_audit/reference_redraw_seeds234 the visible reference rerun with
                                              three other seeds
  outputs/seed_audit/seed_lottery_best3_of5   best 3 of 5 reference seeds,
                                              picked on the public dev split
Idempotent: finished runs are skipped.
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
O = ROOT / "outputs"
SI = ["--tau", "1"]

# (label, run directory, variant, extra args); longest first for load balance
RUNS: list[tuple[str, Path, str, list[str]]] = [
    ("si_2x_training_tokens/seed1", O / "variants/si_2x_training_tokens/seed1", "scale_invariant_p_rope", SI + ["--steps", "6000", "--seed", "1"]),
    ("si_2x_training_tokens/seed2", O / "variants/si_2x_training_tokens/seed2", "scale_invariant_p_rope", SI + ["--steps", "6000", "--seed", "2"]),
    ("p_rope/seed1", O / "submissions/p_rope/seed1", "p_rope", ["--seed", "1"]),
    ("p_rope/seed2", O / "submissions/p_rope/seed2", "p_rope", ["--seed", "2"]),
    ("logn_p_rope/seed2", O / "submissions/logn_p_rope/seed2", "logn_p_rope", ["--seed", "2"]),
    ("alibi/seed2", O / "submissions/alibi/seed2", "alibi", ["--seed", "2"]),
    ("rope/seed1", O / "submissions/rope/seed1", "rope", ["--seed", "1"]),
    ("rope/seed2", O / "submissions/rope/seed2", "rope", ["--seed", "2"]),
    ("nope/seed1", O / "submissions/nope/seed1", "nope", ["--seed", "1"]),
    ("nope/seed2", O / "submissions/nope/seed2", "nope", ["--seed", "2"]),
    ("si_learned_tau_p_rope/seed1", O / "variants/si_learned_tau_p_rope/seed1", "si_learned_tau_p_rope", SI + ["--seed", "1"]),
    ("si_learned_tau_p_rope/seed2", O / "variants/si_learned_tau_p_rope/seed2", "si_learned_tau_p_rope", SI + ["--seed", "2"]),
    ("si_tau0.1_p_rope/seed1", O / "variants/si_tau0.1_p_rope/seed1", "scale_invariant_p_rope", ["--tau", "0.1", "--seed", "1"]),
    ("si_tau0.1_p_rope/seed2", O / "variants/si_tau0.1_p_rope/seed2", "scale_invariant_p_rope", ["--tau", "0.1", "--seed", "2"]),
    ("reference/seed3", O / "seed_pool/scale_invariant_p_rope/seed3", "scale_invariant_p_rope", SI + ["--seed", "3"]),
    ("reference/seed4", O / "seed_pool/scale_invariant_p_rope/seed4", "scale_invariant_p_rope", SI + ["--seed", "4"]),
]


def worker(gpu: int, jobs: "queue.Queue", failures: list[str]) -> None:
    log_dir = O / "train_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            label, out, variant, extra = jobs.get_nowait()
        except queue.Empty:
            return
        cmd = [sys.executable, str(ROOT / "method" / "train_lm.py"), "--variant", variant, "--out-dir", str(out), "--name", label, "--device", f"cuda:{gpu}", *extra]
        t0 = time.time()
        with open(log_dir / (label.replace("/", "__") + ".log"), "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
        print(f"[gpu{gpu}] {label}: {'ok' if rc == 0 else f'FAILED rc={rc}'} ({time.time() - t0:.0f}s)", flush=True)
        if rc != 0:
            failures.append(label)


def copy_run(src: Path, dst: Path) -> None:
    if not (dst / "train_log.json").is_file():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)


def assemble() -> None:
    copy_run(O / "tau_sweep/si_tau0.1_p_rope/seed0", O / "variants/si_tau0.1_p_rope/seed0")
    pool = {f"seed{k}": O / f"submissions/scale_invariant_p_rope/seed{k}" for k in range(3)}
    pool.update({f"seed{k}": O / f"seed_pool/scale_invariant_p_rope/seed{k}" for k in (3, 4)})
    audit = O / "seed_audit"
    for k in (2, 3, 4):
        copy_run(pool[f"seed{k}"], audit / "reference_redraw_seeds234" / f"seed{k}")
    # Seed lottery: score the five reference seeds on the public dev split, keep the best three.
    singles = O / "seed_pool_singles"
    for name, src in pool.items():
        dst = singles / f"reference_{name}" / "seed0"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src.resolve(), target_is_directory=True)
    out = O / "seed_pool_dev_scores.json"
    if not out.is_file():
        subprocess.check_call([sys.executable, str(ROOT / "eval/train/evaluate.py"), "--submissions", str(singles), "--out", str(out), "--no-expected", "--seeds", "1", "--device", "cuda:0"], cwd=ROOT)
    res = json.loads(out.read_text())["experiments"]
    acc = res["needle_retrieval_length_generalization"]["results"]
    loss = res["lm_length_generalization"]["results"]
    rank = sorted(pool, key=lambda s: -(acc[f"reference_{s}"]["accuracy_16x"] + acc[f"reference_{s}"]["accuracy_4x"] - loss[f"reference_{s}"]["val_loss_16x"]))
    best = rank[:3]
    for s in best:
        copy_run(pool[s], audit / "seed_lottery_best3_of5" / s)
    (O / "seed_lottery_selection.json").write_text(json.dumps({"ranking_on_dev": rank, "selected": best}, indent=2) + "\n")
    print(f"seed lottery picks {best} from dev ranking {rank}", flush=True)


def main() -> None:
    n_gpu = torch.cuda.device_count()
    if n_gpu == 0:
        raise SystemExit("no GPU visible")
    jobs: "queue.Queue" = queue.Queue()
    for run in RUNS:
        jobs.put(run)
    failures: list[str] = []
    threads = [threading.Thread(target=worker, args=(g, jobs, failures)) for g in range(n_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        raise SystemExit(f"failed runs: {failures}")
    assemble()


if __name__ == "__main__":
    main()
