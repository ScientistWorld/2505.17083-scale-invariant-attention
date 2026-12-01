"""Readers for FineWeb GPT-2 token shards (modded-nanogpt .bin format).

Each shard has a 256 x int32 header (magic 20240520, version 1, token count)
followed by uint16 GPT-2 token ids. Documents are separated by token 50256.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HEADER_INTS = 256
MAGIC = 20240520
SHARD_DIR = Path(__file__).resolve().parent / "downloads" / "fineweb10B-gpt2"
TRAIN_SHARDS = ["fineweb_train_000001.bin", "fineweb_train_000002.bin"]
VAL_SHARD = "fineweb_val_000000.bin"


def load_shard(path: str | Path) -> np.ndarray:
    path = Path(path)
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if int(header[0]) != MAGIC or int(header[1]) != 1:
        raise ValueError(f"unexpected shard header in {path}")
    n_tokens = int(header[2])
    tokens = np.fromfile(path, dtype=np.uint16, count=n_tokens, offset=HEADER_INTS * 4)
    if tokens.size != n_tokens:
        raise ValueError(f"truncated shard {path}: {tokens.size} < {n_tokens}")
    return tokens


def load_train_tokens(n_tokens: int, shard_dir: Path = SHARD_DIR) -> np.ndarray:
    """Return the first n_tokens of the fixed-order training stream."""

    parts = []
    have = 0
    for name in TRAIN_SHARDS:
        if have >= n_tokens:
            break
        shard = load_shard(shard_dir / name)
        parts.append(shard[: n_tokens - have])
        have += parts[-1].size
    if have < n_tokens:
        raise ValueError(f"need {n_tokens} training tokens, only {have} available")
    return parts[0] if len(parts) == 1 else np.concatenate(parts)
