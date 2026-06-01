"""Scale-invariant attention utilities from Anson et al. (2025).

This module contains the paper's logit transform

    L_t = a_t * base_logit_t + m_t

with the boundary condition a_0^2 = 1, m_0 = 0, giving alpha = beta = exp(1/2).
The index t counts backward from the current query token. For a standard causal
attention matrix with query index i and key index j, t = i - j.
"""

from __future__ import annotations

import math


def scale_invariant_factor(distance: int, tau: float = 10.0) -> tuple[float, float]:
    """Return multiplicative a_t and additive m_t factors for one distance."""

    if distance < 0:
        raise ValueError("distance must be non-negative")
    if tau <= 0:
        raise ValueError("tau must be positive")

    # With alpha = beta = exp(1/2), beta / alpha = 1 and log(alpha) = 1/2:
    # a_t^2 = 1 + 2 log(1 + t/tau), m_t = -2 log(1 + t/tau).
    log_term = math.log1p(distance / tau)
    a = math.sqrt(1.0 + 2.0 * log_term)
    m = -2.0 * log_term
    return a, m


def scale_invariant_tables(length: int, tau: float = 10.0) -> tuple[list[float], list[float]]:
    """Precompute a_t and m_t for distances 0..length-1."""

    factors = [scale_invariant_factor(t, tau=tau) for t in range(length)]
    return [x[0] for x in factors], [x[1] for x in factors]


def transform_logit(base_logit: float, distance: int, tau: float = 10.0) -> float:
    """Apply the paper's position-dependent scale-invariant transform."""

    a, m = scale_invariant_factor(distance, tau=tau)
    return base_logit * a + m


def logn_multiplier(length: int, scale: float = 0.4) -> float:
    """Return the LogN / scalable-softmax multiplier used as a baseline."""

    return scale * math.log(max(length, 2))
