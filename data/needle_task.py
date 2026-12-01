"""Public needle-in-a-haystack prompt builder (training / development side).

A prompt of context length C has C + 1 tokens: the model reads the first C and
predicts the next token at every position. Three needles
"The special magic <city> number is <7 digits>." are inserted at uniformly
random token boundaries of a haystack; the prompt ends with "\\nAnswer:" and
the response "<city>=<digits>;" for every needle, in order of appearance.
A needle counts as retrieved when its city token and all seven digit tokens
are predicted exactly (argmax) given the correct preceding tokens.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FORMAT_PATH = Path(__file__).resolve().parent / "needle_format.json"


def load_format(path: str | Path = FORMAT_PATH) -> dict:
    fmt = json.loads(Path(path).read_text())
    fmt["city_ids"] = np.array(sorted(fmt["cities"].values()), dtype=np.int64)
    return fmt


def overhead_tokens(fmt: dict) -> int:
    n, d = fmt["n_needles"], fmt["n_digits"]
    needle = len(fmt["needle_prefix"]) + 1 + len(fmt["needle_middle"]) + d + len(fmt["needle_suffix"])
    response = 1 + len(fmt["pair_separator"]) + d + len(fmt["item_separator"])
    return n * needle + len(fmt["answer_cue"]) + n * response


def haystack_length(context_len: int, fmt: dict) -> int:
    return context_len + 1 - overhead_tokens(fmt)


def build_prompt(haystack: np.ndarray, rng: np.random.Generator, fmt: dict) -> tuple[np.ndarray, int, list[list[int]]]:
    """Return (tokens[C+1], response_start, scored token positions per needle)."""

    n, d = fmt["n_needles"], fmt["n_digits"]
    cities = rng.choice(fmt["city_ids"], size=n, replace=False)
    digits = rng.integers(0, 10, size=(n, d))
    digit_tok = np.asarray(fmt["digit_tokens"], dtype=np.int64)
    cuts = np.sort(rng.integers(0, haystack.size + 1, size=n))
    pieces: list[np.ndarray] = []
    prev = 0
    for i in range(n):
        pieces.append(haystack[prev : cuts[i]].astype(np.int64))
        needle = (
            list(fmt["needle_prefix"]) + [int(cities[i])] + list(fmt["needle_middle"])
            + digit_tok[digits[i]].tolist() + list(fmt["needle_suffix"])
        )
        pieces.append(np.asarray(needle, dtype=np.int64))
        prev = cuts[i]
    pieces.append(haystack[prev:].astype(np.int64))
    pieces.append(np.asarray(fmt["answer_cue"], dtype=np.int64))
    response_start = int(sum(p.size for p in pieces))
    scored: list[list[int]] = []
    pos = response_start
    for i in range(n):
        item = [int(cities[i])] + list(fmt["pair_separator"]) + digit_tok[digits[i]].tolist() + list(fmt["item_separator"])
        pieces.append(np.asarray(item, dtype=np.int64))
        city_pos = pos
        digit_pos = [pos + 1 + len(fmt["pair_separator"]) + j for j in range(d)]
        scored.append([city_pos] + digit_pos)
        pos += len(item)
    tokens = np.concatenate(pieces)
    return tokens, response_start, scored
