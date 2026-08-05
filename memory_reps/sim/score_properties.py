#!/usr/bin/env python3
"""Score nuclear simulations on the six table-quality properties (pilot)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs" / "sim_nuclear"
RAW = OUT / "nuclear_raw.csv"


def _clip01(x):
    return float(np.clip(x, 0, 1))


def property_scores(row: pd.Series) -> dict:
    # Structure: regime accuracy vs chance 0.25
    s_struct = _clip01((row.get("regime_acc", np.nan) - 0.25) / 0.75)
    # Personalization: wb_ratio mapped softly
    wb = row.get("wb_ratio", np.nan)
    s_pers = _clip01(np.tanh(np.log1p(max(wb, 0)) / 3.0)) if np.isfinite(wb) else np.nan
    # Persistence: rho_lag1
    s_persis = _clip01(row.get("rho_lag1", np.nan)) if np.isfinite(row.get("rho_lag1", np.nan)) else np.nan
    # Interpretability / recovery: Procrustes + CCA
    proc = row.get("procrustes_corr", np.nan)
    cca = row.get("mean_cca", np.nan)
    s_interp = _clip01(np.nanmean([proc, cca]))
    # Robustness: not available per row in pilot → NaN
    s_rob = np.nan
    # Reusability: down_r2 / down_acc
    s_reuse = _clip01(np.nanmean([
        row.get("down_r2", np.nan),
        row.get("down_acc", np.nan) if np.isfinite(row.get("down_acc", np.nan)) else np.nan,
    ]))
    scores = {
        "S_structure": s_struct,
        "S_personalization": s_pers,
        "S_persistence": s_persis,
        "S_interpretability": s_interp,
        "S_robustness": s_rob,
        "S_reusability": s_reuse,
    }
    vals = [v for v in scores.values() if np.isfinite(v)]
    scores["Q"] = float(np.mean(vals)) if vals else np.nan
    return scores


def main():
    raw = pd.read_csv(RAW)
    scored = []
    for _, row in raw.iterrows():
        s = property_scores(row)
        s.update({
            "sim_block": row["sim_block"],
            "scenario": row["scenario"],
            "estimator": row["estimator"],
            "W0": row.get("W0"),
            "W": row.get("W"),
            "sigma_tau": row.get("sigma_tau"),
            "regime_mode": row.get("regime_mode"),
            "seed": row.get("seed"),
            "procrustes_corr": row.get("procrustes_corr"),
            "regime_acc": row.get("regime_acc"),
            "wb_ratio": row.get("wb_ratio"),
        })
        scored.append(s)
    df = pd.DataFrame(scored)
    df.to_csv(OUT / "nuclear_property_scores.csv", index=False)

    # summaries by block × estimator × scenario
    keys = ["sim_block", "scenario", "estimator", "W0", "W", "sigma_tau", "regime_mode"]
    metrics = ["Q", "S_structure", "S_personalization", "S_persistence", "S_interpretability", "S_reusability", "procrustes_corr", "regime_acc"]
    rows = []
    for key, g in df.groupby([k for k in keys if k in df.columns], dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        rec = dict(zip([k for k in keys if k in df.columns], key))
        rec["n_mc"] = len(g)
        for m in metrics:
            if m in g:
                rec[f"{m}_mean"] = float(g[m].mean())
                rec[f"{m}_se"] = float(g[m].std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0
        rows.append(rec)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "nuclear_property_summary.csv", index=False)

    # print highlights
    print("=== Sim I recovery: Q by scenario × estimator ===")
    s1 = summ[summ.sim_block == "I_recovery"]
    print(s1.pivot_table(index="scenario", columns="estimator", values="Q_mean").round(3).to_string())
    print("\n=== Sim V negative: structure vs interpretability (transformer) ===")
    s5 = summ[(summ.sim_block == "V_negative") & (summ.estimator == "transformer")]
    print(s5[["S_structure_mean", "S_interpretability_mean", "Q_mean", "regime_acc_mean", "procrustes_corr_mean"]].round(3).to_string(index=False))
    print("\n=== Sim IV window: transformer Q (W0 × W) ===")
    s4 = summ[(summ.sim_block == "IV_window") & (summ.estimator == "transformer")]
    if len(s4):
        print(s4.pivot_table(index="W0", columns="W", values="Q_mean").round(3).to_string())
    print("wrote", OUT / "nuclear_property_summary.csv")


if __name__ == "__main__":
    main()
