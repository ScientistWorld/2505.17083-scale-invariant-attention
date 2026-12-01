#!/usr/bin/env python3
"""Build the hidden test text assets (run once on a node with internet).

Provenance: the hidden test text is a contiguous slice of a FineWeb GPT-2
token shard that no public script downloads and that no training code reads.
The slice is committed under eval/test/assets/ so the hidden test needs no
network access. Only eval/test/ knows which shard and offset were used.

Outputs (raw little-endian uint16 GPT-2 token ids):
  assets/lm_tokens.u16       262,145 tokens for length-generalization loss
  assets/needle_pool.u16     393,216 tokens of haystack filler for retrieval

Plain Python only (no numpy needed).
"""

from __future__ import annotations

import array
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/main/fineweb_train_000071.bin"
HEADER_BYTES = 1024
START_TOKEN = 23_456_789
LM_TOKENS = 64 * 4096 + 1
POOL_TOKENS = 96 * 4096


def fetch_range(start_byte: int, n_bytes: int) -> bytes:
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start_byte}-{start_byte + n_bytes - 1}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if len(data) != n_bytes:
        raise RuntimeError(f"expected {n_bytes} bytes, got {len(data)}")
    return data


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = LM_TOKENS + POOL_TOKENS
    raw = fetch_range(HEADER_BYTES + 2 * START_TOKEN, 2 * total)
    if sys.byteorder != "little":
        raise SystemExit("run on a little-endian host")
    toks = array.array("H")
    toks.frombytes(raw)
    lm = toks[:LM_TOKENS]
    pool = toks[LM_TOKENS:]
    for name, arr in (("lm_tokens.u16", lm), ("needle_pool.u16", pool)):
        payload = arr.tobytes()
        (out_dir / name).write_bytes(payload)
        print(name, len(arr), hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    main()
