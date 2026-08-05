"""Lag-weight scenarios for the true memory operator."""

from __future__ import annotations

import numpy as np


def _normalize(w: np.ndarray) -> np.ndarray:
    s = w.sum()
    return w / s if s > 0 else w


def weights_exponential(W0: int, tau: float) -> np.ndarray:
    ell = np.arange(W0, dtype=float)
    return _normalize(np.exp(-ell / max(tau, 1e-6)))


def weights_gamma(W0: int, shape: float = 3.0, scale: float = 3.0) -> np.ndarray:
    """Unimodal delayed memory; peak away from lag 0 for shape > 1."""
    ell = np.arange(W0, dtype=float)
    # Gamma density on lag+epsilon
    from math import gamma as gamma_fn

    x = ell + 1e-6
    w = (x ** (shape - 1)) * np.exp(-x / scale) / (gamma_fn(shape) * (scale**shape))
    return _normalize(w)


def weights_biphasic(
    W0: int,
    tau_fast: float = 2.0,
    shape: float = 4.0,
    scale: float = 4.0,
    alpha: float = 0.45,
) -> np.ndarray:
    return _normalize(
        alpha * weights_exponential(W0, tau_fast) + (1.0 - alpha) * weights_gamma(W0, shape, scale)
    )


def build_weight_tensor(
    scenario: str,
    q0: int,
    p: int,
    W0: int,
    tau: float | np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Returns w[k, j, ell] for one subject (or shared if tau scalar).
    Scenarios A/C/D share channel loadings; F returns zeros (caller sets m0).
    """
    w = np.zeros((q0, p, W0), dtype=float)
    if scenario == "F":
        return w

    if np.isscalar(tau):
        taus = np.full(q0, float(tau))
    else:
        taus = np.asarray(tau, dtype=float)
        if taus.size == 1:
            taus = np.full(q0, float(taus.item()))

    # Channel loadings: which exposures feed which latent component
    load = rng.normal(size=(q0, p))
    load = load / np.linalg.norm(load, axis=1, keepdims=True).clip(1e-8)

    for k in range(q0):
        if scenario == "A":
            base = weights_exponential(W0, float(taus[k]))
        elif scenario == "C":
            base = weights_gamma(W0, shape=2.5 + 0.5 * k, scale=2.5 + 0.3 * k)
        elif scenario == "D":
            base = weights_biphasic(W0, tau_fast=max(1.0, float(taus[k]) * 0.4))
        else:
            raise ValueError(f"Unknown scenario {scenario}")
        for j in range(p):
            w[k, j, :] = load[k, j] * base
    return w


def apply_memory(
    x: np.ndarray,
    w: np.ndarray,
    interaction: bool = False,
    kappa: float = 0.15,
) -> np.ndarray:
    """
    x: (T, p), w: (q0, p, W0) -> m0: (T, q0)
    Optional interaction on component 2 using channels 0 and 1 (Scenario E lite).
    """
    T, p = x.shape
    q0, p_w, W0 = w.shape
    assert p == p_w
    m0 = np.zeros((T, q0), dtype=float)
    for t in range(T):
        for k in range(q0):
            s = 0.0
            for ell in range(W0):
                tt = t - ell
                if tt < 0:
                    continue
                s += float(np.dot(w[k, :, ell], x[tt]))
            m0[t, k] = s
    if interaction and q0 >= 3 and p >= 2:
        # Approximate product of filtered channel 0 and 1 using first-row weights
        f0 = np.zeros(T)
        f1 = np.zeros(T)
        ww0 = w[0, 0] if np.any(w[0, 0]) else np.ones(W0) / W0
        ww1 = w[0, 1] if np.any(w[0, 1]) else np.ones(W0) / W0
        for t in range(T):
            for ell in range(W0):
                tt = t - ell
                if tt >= 0:
                    f0[t] += ww0[ell] * x[tt, 0]
                    f1[t] += ww1[ell] * x[tt, 1]
        m0[:, 2] = m0[:, 2] + kappa * f0 * f1
    return m0
