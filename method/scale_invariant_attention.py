"""Scale-invariant attention utilities from Anson et al. (2025).

This module contains the paper's logit transform

    L_t = a_t * base_logit_t + m_t

with the boundary condition a_0^2 = 1, m_0 = 0, giving alpha = beta = exp(1/2).
The index t counts backward from the current query token. For a standard causal
attention matrix with query index i and key index j, t = i - j.
"""

from __future__ import annotations

import numpy as np


def scale_invariant_factors(distances: np.ndarray, tau: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Return multiplicative a_t and additive m_t factors for distances t."""

    t = np.asarray(distances, dtype=np.float64)
    if np.any(t < 0):
        raise ValueError("distances must be non-negative")
    if tau <= 0:
        raise ValueError("tau must be positive")

    # With alpha = beta = exp(1/2), beta / alpha = 1 and log(alpha) = 1/2.
    a_squared = 2.0 * (np.log1p(t / tau) - 0.5 + 1.0)
    a = np.sqrt(a_squared)
    m = -a_squared + 1.0
    return a, m


def transform_logits(base_logits: np.ndarray, tau: float = 10.0) -> np.ndarray:
    """Apply the paper's position-dependent scale-invariant logit transform."""

    distances = np.arange(base_logits.shape[-1], dtype=np.float64)
    a, m = scale_invariant_factors(distances, tau=tau)
    return base_logits * a + m


def logn_transform(base_logits: np.ndarray, scale: float = 0.4) -> np.ndarray:
    """Apply the LogN / scalable-softmax transform used as a paper baseline."""

    n = base_logits.shape[-1]
    return base_logits * (scale * np.log(max(n, 2)))


def stable_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def attention_entropy(weights: np.ndarray) -> np.ndarray:
    safe = np.clip(weights, 1e-300, 1.0)
    return -np.sum(weights * np.log(safe), axis=-1)

