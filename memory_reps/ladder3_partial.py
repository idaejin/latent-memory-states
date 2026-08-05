#!/usr/bin/env python3
"""Ladder 3: marginal and within-regime partial correlations for PC scores."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.windows import load_windows


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 30:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def _partial_within_regime(pc: np.ndarray, feat: np.ndarray, regime: np.ndarray) -> float:
    """Average within-regime Pearson r (Fisher z), excluding tiny groups."""
    zs, ns = [], []
    for g in np.unique(regime):
        m = (regime == g) & np.isfinite(pc) & np.isfinite(feat)
        if m.sum() < 40:
            continue
        r = np.corrcoef(pc[m], feat[m])[0, 1]
        if not np.isfinite(r) or abs(r) >= 0.999:
            continue
        zs.append(np.arctanh(np.clip(r, -0.999, 0.999)))
        ns.append(m.sum())
    if not zs:
        return float("nan")
    # sample-size weighted Fisher mean
    w = np.asarray(ns, dtype=float)
    zbar = np.average(zs, weights=w)
    return float(np.tanh(zbar))


def main(out_dir: Path | None = None) -> pd.DataFrame:
    out = out_dir or (Path(__file__).resolve().parent / "outputs")
    bundle = load_windows(out)
    emb = np.load(out / "embeddings.npz")
    z = emb["z"]
    y = emb["y"]
    interpret = bundle["interpret"]
    names = bundle["interpret_names"]

    pcs = PCA(n_components=min(4, z.shape[1]), random_state=42).fit_transform(
        StandardScaler().fit_transform(z)
    )

    rows = []
    for d in range(pcs.shape[1]):
        for j, name in enumerate(names):
            feat = interpret[:, j]
            r_m = _pearson(pcs[:, d], feat)
            r_p = _partial_within_regime(pcs[:, d], feat, y)
            rows.append(
                {
                    "pc": f"PC{d+1}",
                    "feature": name,
                    "pearson_r": r_m,
                    "partial_r_within_regime": r_p,
                    "n": int(np.isfinite(feat).sum()),
                    "abs_r": abs(r_m) if np.isfinite(r_m) else 0.0,
                }
            )
    df = pd.DataFrame(rows).sort_values("abs_r", ascending=False)
    df.drop(columns=["abs_r"]).to_csv(out / "ladder3_partial_correlations.csv", index=False)

    # Top table for the paper: features of scientific interest
    keep = [
        "internal_sleep_quality",
        "internal_ctl28",
        "internal_atl",
        "internal_daily_load",
        "internal_acwr",
        "internal_stress",
        "internal_fatigue",
        "internal_soreness",
    ]
    top = df[df["feature"].isin(keep)].copy()
    # one best PC per feature by |marginal r|
    top["abs_r"] = top["pearson_r"].abs()
    best = top.sort_values("abs_r", ascending=False).groupby("feature", as_index=False).first()
    best = best.sort_values("abs_r", ascending=False)
    best.drop(columns=["abs_r"]).to_csv(out / "ladder3_top_for_paper.csv", index=False)

    summary = {
        "n_pairs": int(len(df)),
        "n_surviving_partial_abs_ge_0_2": int((df["partial_r_within_regime"].abs() >= 0.2).sum()),
        "top_marginal": best.head(8).to_dict(orient="records"),
    }
    (out / "ladder3_partial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return df


if __name__ == "__main__":
    main()
