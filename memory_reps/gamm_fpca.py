#!/usr/bin/env python3
"""
GAMM-style smooth associations and FPCA of latent trajectories.

GAMM: player-demeaned PC ~ B-spline(feature) + Team×Season (via GLMGam on residuals,
then report EDF-like effective complexity via spline df). Full REML GAMM with
random intercepts is approximated by: (1) residualize Team×Season+player,
(2) fit GAM on residuals.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.make_table_validation_figs import load_table

OUT = Path(__file__).resolve().parent / "outputs"
FIG = Path(__file__).resolve().parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {"accent": "#0b6e4f", "accent2": "#b45309", "accent3": "#1d4e89", "muted": "#5c5c5c"}


def _style():
    mpl.rcParams.update({"font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def residualize(y, meta):
    df = meta.copy()
    df["y"] = y
    df["reg"] = df["team"].astype(str) + "-" + df["season"].astype(str)
    y1 = df["y"] - df.groupby("reg")["y"].transform("mean")
    df["y1"] = y1
    return (df["y1"] - df.groupby("player")["y1"].transform("mean")).to_numpy()


def fit_gam_curve(x, y, df_spline: int = 6):
    """GLMGam with B-splines on residualized y vs raw x."""
    from statsmodels.gam.api import BSplines, GLMGam

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 100:
        return None
    # subsample for speed if huge
    if len(x) > 4000:
        rng = np.random.default_rng(0)
        sel = rng.choice(len(x), 4000, replace=False)
        x, y = x[sel], y[sel]
    order = np.argsort(x)
    x, y = x[order], y[order]
    bs = BSplines(x[:, None], df=[df_spline], degree=[3])
    try:
        gam = GLMGam(y, smoother=bs)
        res = gam.fit()
    except Exception as e:
        print("GAM failed", e)
        return None
    grid = np.linspace(np.quantile(x, 0.05), np.quantile(x, 0.95), 100)
    try:
        yhat = np.asarray(res.predict(exog_smooth=grid[:, None])).ravel()
    except Exception:
        yhat = np.interp(grid, x, np.asarray(res.fittedvalues).ravel())
    ss_res = np.sum((y - res.fittedvalues) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2) + 1e-12
    r2 = 1 - ss_res / ss_tot
    return {
        "grid": grid,
        "yhat": yhat,
        "x_sample": x[:: max(1, len(x) // 400)],
        "y_sample": y[:: max(1, len(y) // 400)],
        "r2": float(r2),
        "df": df_spline,
        "n": int(len(x)),
    }


def run_gamm(data):
    names = data["interpret_names"]
    interp = data["interpret"]
    # prefer ensemble mean PCs
    unc = OUT / "uncertainty" / "ensemble_states.npz"
    if unc.exists():
        M = np.load(unc)["m_bar"]
    else:
        M = data["z"]
    pcs = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(M))
    meta = data["meta"]
    targets = [
        (1, "PC2", "internal_sleep_quality", "Sleep quality"),
        (2, "PC3", "internal_ctl28", "CTL28"),
        (3, "PC4", "internal_acwr", "ACWR"),
    ]
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    rows = []
    for ax, (j, pcname, feat, lab) in zip(axes, targets):
        if feat not in names:
            ax.set_visible(False)
            continue
        x = interp[:, names.index(feat)]
        y = residualize(pcs[:, j], meta)
        fit = fit_gam_curve(x, y, df_spline=6)
        ax.scatter(x[np.isfinite(x) & np.isfinite(y)][::10], y[np.isfinite(x) & np.isfinite(y)][::10],
                   s=3, alpha=0.12, c=COLORS["muted"], edgecolors="none")
        if fit:
            ax.plot(fit["grid"], fit["yhat"], color=COLORS["accent"], lw=2.2)
            ax.text(0.04, 0.96, f"GAM $R^2$={fit['r2']:.2f}; df={fit['df']}", transform=ax.transAxes,
                    va="top", fontsize=8, color=COLORS["muted"])
            rows.append({"pc": pcname, "feature": feat, "gam_r2": fit["r2"], "df": fit["df"], "n": fit["n"]})
        ax.set_xlabel(lab)
        ax.set_ylabel(f"{pcname} (adj.)")
        ax.set_title(f"{pcname} ~ s({lab})")
    fig.suptitle("GAM smooths after Team×Season and player adjustment", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig_table_gamm_proper")
    pd.DataFrame(rows).to_csv(OUT / "gamm_summary.csv", index=False)
    return rows


def run_fpca(data, n_basis_players: int = 40):
    """
    Functional PCA on univariate PC3 trajectories (load axis) for players with
    enough time points. Align by calendar week index within player season.
    """
    unc = OUT / "uncertainty" / "ensemble_states.npz"
    M = np.load(unc)["m_bar"] if unc.exists() else data["z"]
    pcs = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(M))
    meta = data["meta"].copy()
    meta["PC3"] = pcs[:, 2]
    meta["PC2"] = pcs[:, 1]
    meta["t"] = meta.groupby("player")["end_date"].rank(method="first").astype(int)

    # build matrix players × time (pad/truncate to T0)
    counts = meta.groupby("player").size().sort_values(ascending=False)
    players = counts[counts >= 12].head(n_basis_players).index.tolist()
    T0 = int(np.median([counts[p] for p in players]))
    T0 = int(np.clip(T0, 12, 30))
    mat = []
    kept = []
    for p in players:
        sub = meta[meta["player"] == p].sort_values("end_date")
        y = sub["PC3"].to_numpy()
        if len(y) < T0:
            continue
        # interpolate to length T0 on [0,1]
        t_old = np.linspace(0, 1, len(y))
        t_new = np.linspace(0, 1, T0)
        mat.append(np.interp(t_new, t_old, y))
        kept.append(p)
    mat = np.asarray(mat)
    if len(mat) < 8:
        print("too few trajectories for FPCA")
        return None

    # FPCA via PCA on densely observed curves (discrete approximation)
    fpca = PCA(n_components=min(3, len(mat) - 1), random_state=0)
    scores = fpca.fit_transform(mat)
    mean_curve = mat.mean(axis=0)
    harmonics = fpca.components_
    var = fpca.explained_variance_ratio_

    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
    t = np.linspace(0, 1, T0)
    axes[0].plot(t, mean_curve, color=COLORS["accent"], lw=2)
    axes[0].set_title("Mean PC3 trajectory")
    axes[0].set_xlabel("Normalized time")
    for k in range(min(2, len(harmonics))):
        axes[1].plot(t, mean_curve + 2 * np.sqrt(fpca.explained_variance_[k]) * harmonics[k],
                     color=COLORS["accent3"], lw=1.5, label=f"+2 sd FPC{k+1}")
        axes[1].plot(t, mean_curve - 2 * np.sqrt(fpca.explained_variance_[k]) * harmonics[k],
                     color=COLORS["accent2"], lw=1.5, ls="--", label=f"-2 sd FPC{k+1}")
    axes[1].plot(t, mean_curve, color="k", lw=1.2)
    axes[1].set_title("FPCA effect on mean (±2 sd)")
    axes[1].set_xlabel("Normalized time")
    axes[1].legend(frameon=False, fontsize=7)
    # scores scatter colored by team of player
    team = [meta.loc[meta["player"] == p, "team"].iloc[0] for p in kept]
    for tm, c in [("TeamA", COLORS["accent"]), ("TeamB", COLORS["accent3"])]:
        m = np.array(team) == tm
        if m.any():
            axes[2].scatter(scores[m, 0], scores[m, 1] if scores.shape[1] > 1 else np.zeros(m.sum()),
                            s=28, alpha=0.75, c=c, label=tm)
    axes[2].set_xlabel("FPC1 score")
    axes[2].set_ylabel("FPC2 score")
    axes[2].set_title("Player trajectory scores")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle("Functional PCA of PC3 (load-related) trajectories", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig_table_fpca")

    summary = {
        "n_players": len(kept),
        "T0": T0,
        "var_explained": var.tolist(),
        "note": "Discrete FPCA on PC3 curves aligned to normalized time within player.",
    }
    (OUT / "fpca_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    return summary


def main():
    data = load_table()
    print("GAMM…")
    run_gamm(data)
    print("FPCA…")
    run_fpca(data)


if __name__ == "__main__":
    main()
