"""Map raw evaluation metrics onto the six-property scores and Q."""

from __future__ import annotations

import numpy as np

METRIC_COLUMNS = [
    "Scenario",
    "Replicate",
    "Method",
    "Window",
    "Dimension",
    "Recoverability",
    "Personalization",
    "Persistence",
    "Interpretability",
    "Stability",
    "Reusability",
    "Q",
    "Runtime",
]


def _clip01(x) -> float:
    return float(np.clip(x, 0.0, 1.0))


def metrics_from_evaluation(raw: dict) -> dict:
    """
    Property scores aligned with Paper-1 tests:
      Recoverability  ~ regime structure (P1)
      Personalization ~ within/between (P2)
      Persistence     ~ lag-1 coherence (P3)
      Interpretability~ Procrustes/CCA recovery of m0 (P4)
      Stability       ~ NaN within a single replicate (needs multi-config)
      Reusability     ~ frozen downstream probe (P6)
    """
    s_rec = _clip01((raw.get("regime_acc", np.nan) - 0.25) / 0.75)
    wb = raw.get("wb_ratio", np.nan)
    s_pers = _clip01(np.tanh(np.log1p(max(float(wb), 0.0)) / 3.0)) if np.isfinite(wb) else np.nan
    rho = raw.get("rho_lag1", np.nan)
    s_persis = _clip01(rho) if np.isfinite(rho) else np.nan
    proc = raw.get("procrustes_corr", np.nan)
    cca = raw.get("mean_cca", np.nan)
    s_interp = _clip01(np.nanmean([proc, cca]))
    s_stab = raw.get("stability", np.nan)  # filled only by multi-config analyses
    s_reuse = _clip01(
        np.nanmean(
            [
                raw.get("down_r2", np.nan),
                raw.get("down_acc", np.nan),
            ]
        )
    )
    scores = {
        "Recoverability": s_rec,
        "Personalization": s_pers,
        "Persistence": s_persis,
        "Interpretability": s_interp,
        "Stability": s_stab,
        "Reusability": s_reuse,
    }
    finite = [v for v in scores.values() if np.isfinite(v)]
    scores["Q"] = float(np.mean(finite)) if finite else float("nan")
    return scores
