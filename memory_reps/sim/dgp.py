"""Data-generating process for the paper 1 simulation study."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lag_weights import apply_memory, build_weight_tensor


@dataclass
class DGPConfig:
    n_subjects: int = 60
    n_days: int = 120
    n_channels: int = 4
    q0: int = 3
    W0: int = 28
    scenario: str = "A"  # A, C, D, F
    tau0: float = 5.0
    sigma_tau: float = 0.0
    sigma_a: float = 0.5
    sigma_eps: float = 0.75
    phi: float = 0.35
    regime_mode: str = "exposure"  # exposure | physiology
    n_regimes: int = 4
    interaction: bool = False
    mcar_keep: float = 1.0  # observation probability
    seed: int = 0


@dataclass
class SimPanel:
    x: np.ndarray  # (N, T, p)
    mask: np.ndarray  # (N, T, p) 1=observed
    m0: np.ndarray  # (N, T, q0)
    regime: np.ndarray  # (N,) subject regime id
    tau: np.ndarray  # (N,)
    subject_ids: np.ndarray


def generate_panel(cfg: DGPConfig) -> SimPanel:
    rng = np.random.default_rng(cfg.seed)
    N, T, p = cfg.n_subjects, cfg.n_days, cfg.n_channels
    regime = rng.integers(0, cfg.n_regimes, size=N)
    # Regime means for each channel
    regime_mu = rng.normal(scale=1.0, size=(cfg.n_regimes, p))

    a = rng.normal(scale=cfg.sigma_a, size=(N, p))
    u = rng.normal(scale=cfg.sigma_tau, size=N) if cfg.sigma_tau > 0 else np.zeros(N)
    tau = cfg.tau0 * np.exp(u)

    x = np.zeros((N, T, p), dtype=float)
    for i in range(N):
        mu = regime_mu[regime[i]]
        tau_i = float(tau[i])
        if cfg.regime_mode == "physiology":
            # Regime also shifts memory timescale
            tau_i = tau_i * (1.0 + 0.35 * (regime[i] - 1.5))
        for t in range(T):
            eps = rng.normal(scale=cfg.sigma_eps, size=p)
            ar = cfg.phi * x[i, t - 1] if t > 0 else 0.0
            x[i, t] = mu + a[i] + ar + eps

    m0 = np.zeros((N, T, cfg.q0), dtype=float)
    for i in range(N):
        w = build_weight_tensor(
            cfg.scenario,
            cfg.q0,
            p,
            cfg.W0,
            tau[i] if cfg.scenario == "A" else cfg.tau0,
            rng,
        )
        if cfg.scenario == "F":
            # Negative control: no stable memory of exposures
            m0[i] = rng.normal(size=(T, cfg.q0))
        else:
            m0[i] = apply_memory(x[i], w, interaction=cfg.interaction)

    mask = np.ones_like(x)
    if cfg.mcar_keep < 1.0:
        mask = (rng.random(x.shape) < cfg.mcar_keep).astype(float)
        x_obs = x * mask
    else:
        x_obs = x.copy()

    return SimPanel(
        x=x_obs,
        mask=mask,
        m0=m0,
        regime=regime,
        tau=tau,
        subject_ids=np.arange(N),
    )


def make_windows(
    panel: SimPanel,
    W: int,
    stride: int = 7,
    include_masks: bool = True,
) -> dict:
    """
    Returns arrays:
      X: (n_win, W, n_feat) with values [+ masks]
      y_regime: (n_win,)
      m0: (n_win, q0) true state at window end
      subject: (n_win,)
      t_end: (n_win,)
    """
    N, T, p = panel.x.shape
    feats = []
    y = []
    m0s = []
    subs = []
    tends = []
    for i in range(N):
        for t_end in range(W - 1, T, stride):
            sl = slice(t_end - W + 1, t_end + 1)
            vals = panel.x[i, sl]  # (W, p)
            msk = panel.mask[i, sl]
            if include_masks:
                feat = np.concatenate([vals, msk], axis=-1)
            else:
                feat = vals
            feats.append(feat)
            y.append(panel.regime[i])
            m0s.append(panel.m0[i, t_end])
            subs.append(i)
            tends.append(t_end)
    return {
        "X": np.stack(feats).astype(np.float32),
        "y_regime": np.asarray(y, dtype=np.int64),
        "m0": np.stack(m0s).astype(np.float32),
        "subject": np.asarray(subs, dtype=np.int64),
        "t_end": np.asarray(tends, dtype=np.int64),
        "n_value_channels": p,
    }


def subject_split(subjects: np.ndarray, test_frac: float = 0.25, seed: int = 0):
    rng = np.random.default_rng(seed)
    uniq = np.unique(subjects)
    rng.shuffle(uniq)
    n_test = max(1, int(round(len(uniq) * test_frac)))
    test = set(uniq[:n_test].tolist())
    train_idx = np.array([s not in test for s in subjects])
    test_idx = ~train_idx
    return train_idx, test_idx
