#!/usr/bin/env python3
"""
Table-validation figures for Paper 1.

Validates the longitudinal table of latent memory states m_i(t) via geometry,
trajectories, subspaces and statistical utility — not via a single label score.

Main figures (manuscript Figures 1–4):
  fig_table_pipeline        — 28-day history → operator → table → statistical analysis
  fig_table_pca             — PCA geometry of the latent table
  fig_table_personalization — within- vs between-player cosine + player ICC
  fig_table_persistence     — ρ_m(h) with bootstrap bands and half-life
Secondary / appendix:
  fig_table_personalization3, trajectories, gamm, variance, incremental, …
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.windows import load_windows

OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parent / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#1c1c1c",
    "muted": "#5c5c5c",
    "accent": "#0b6e4f",
    "accent2": "#b45309",
    "accent3": "#1d4e89",
    "accent4": "#6d28d9",
    "panel": "#f7f7f5",
    "grid": "#d9d9d4",
    "same": "#0b6e4f",
    "same_reg": "#1d4e89",
    "diff_reg": "#b45309",
}
REGIME_COLORS = ["#0b6e4f", "#1d4e89", "#b45309", "#9b2226"]


def _style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _box(ax, xy, w, h, text, fc, fontsize=8.2):
    patch = FancyBboxPatch(
        xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.1, facecolor=fc, edgecolor=COLORS["ink"],
    )
    ax.add_patch(patch)
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=COLORS["ink"], wrap=True)


def load_table():
    bundle = load_windows(OUT_DIR)
    emb = np.load(OUT_DIR / "embeddings.npz")
    z = emb["z"]
    y = emb["y"]
    meta = pd.DataFrame([json.loads(l) for l in (OUT_DIR / "windows_meta.jsonl").read_text().splitlines() if l.strip()])
    assert len(meta) == len(z)
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    meta["player"] = meta["player_key"]
    meta["regime"] = y
    names = bundle["interpret_names"]
    interpret = bundle["interpret"]
    # PCA on standardized z
    scaler = StandardScaler()
    zs = scaler.fit_transform(z)
    pca = PCA(n_components=min(8, z.shape[1]), random_state=42)
    pcs = pca.fit_transform(zs)
    return {
        "z": z,
        "pcs": pcs,
        "pca": pca,
        "y": y,
        "meta": meta,
        "interpret": interpret,
        "interpret_names": list(names),
        "test_idx": emb["test_idx"],
        "train_idx": emb["train_idx"],
    }


# ---------------------------------------------------------------------------
# Fig 1 — pipeline emphasizing the table
# ---------------------------------------------------------------------------
def fig_pipeline():
    """Figure 1 — conceptual object: history → operator → table → analysis."""
    _style()
    fig, ax = plt.subplots(figsize=(10.0, 2.35))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.35)
    ax.axis("off")
    boxes = [
        (0.20, 0.55, 2.05, 1.25, "28-day history\n$H_{i,t}$", "#e8f0ec"),
        (2.75, 0.55, 2.15, 1.25, "Memory operator\n$\\widehat{\\mathcal{M}}_\\theta$", "#e7eef6"),
        (5.40, 0.45, 2.35, 1.45, "Latent memory table\n$\\mathcal{T}=\\{\\widehat m_i(t),\\widehat\\Sigma_i(t)\\}$", "#f7efe4"),
        (8.20, 0.55, 1.60, 1.25, "Statistical\nanalysis", "#f3e8e8"),
    ]
    for b in boxes:
        _box(ax, (b[0], b[1]), b[2], b[3], b[4], b[5], fontsize=8.6)
    for x0, x1 in [(2.25, 2.75), (4.90, 5.40), (7.75, 8.20)]:
        ax.annotate("", xy=(x1, 1.15), xytext=(x0, 1.15),
                    arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=1.5))
    ax.set_title("Latent memory tables as the scientific object", loc="left", fontweight="bold")
    _save(fig, "fig_table_pipeline")


# ---------------------------------------------------------------------------
# Fig 2 — PCA geometry with centroids
# ---------------------------------------------------------------------------
def fig_pca(data):
    _style()
    idx = data["test_idx"]
    pcs = data["pcs"][idx]
    y = data["y"][idx]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    labels = ["TeamA–2020", "TeamA–2021", "TeamB–2020", "TeamB–2021"]
    for g in range(4):
        m = y == g
        ax.scatter(pcs[m, 0], pcs[m, 1], s=10, alpha=0.35, c=REGIME_COLORS[g],
                   label=labels[g], edgecolors="none")
        if m.sum() > 5:
            mu = pcs[m, :2].mean(axis=0)
            cov = np.cov(pcs[m, 0], pcs[m, 1])
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            w, h = 2 * np.sqrt(np.maximum(vals, 1e-8))
            ell = Ellipse(xy=mu, width=w, height=h, angle=theta,
                          facecolor="none", edgecolor=REGIME_COLORS[g], lw=1.6)
            ax.add_patch(ell)
            ax.scatter([mu[0]], [mu[1]], c=REGIME_COLORS[g], s=60, marker="X", zorder=5)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Geometry of the latent-state table (held-out athletes)")
    _save(fig, "fig_table_pca")


# ---------------------------------------------------------------------------
# Fig 3 — three-way personalization
# ---------------------------------------------------------------------------
def _pair_cosines(z, meta, max_pairs=4000, seed=0, min_lag_steps=2):
    """
    Three-way cosine comparisons.
    Same-athlete pairs require at least `min_lag_steps` window separation to
    reduce mechanical overlap from stride-7 / 28-day windows.
    """
    rng = np.random.default_rng(seed)
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    players = meta["player"].to_numpy()
    regimes = meta["regime"].to_numpy() if "regime" in meta else meta["team_season_label"].to_numpy()
    dates = pd.to_datetime(meta["end_date"]).to_numpy()
    n = len(z)
    same_player, same_reg, diff_reg = [], [], []
    for p in np.unique(players):
        idx = np.where(players == p)[0]
        if len(idx) < 2:
            continue
        order = np.argsort(dates[idx])
        idx = idx[order]
        for a in range(len(idx)):
            for b in range(a + min_lag_steps, len(idx)):
                same_player.append(float(zn[idx[a]] @ zn[idx[b]]))
    # between players
    for _ in range(max_pairs):
        a, b = rng.integers(0, n, size=2)
        if players[a] == players[b]:
            continue
        c = float(zn[a] @ zn[b])
        if regimes[a] == regimes[b]:
            same_reg.append(c)
        else:
            diff_reg.append(c)
    return (
        np.asarray(same_player),
        np.asarray(same_reg[:max_pairs]),
        np.asarray(diff_reg[:max_pairs]),
    )


def fig_personalization(data):
    """Figure 3 — within- vs between-player similarity, with player ICC on PCs."""
    _style()
    sp, sr, dr = _pair_cosines(data["z"], data["meta"].assign(regime=data["y"]))
    between = np.concatenate([sr, dr]) if len(sr) and len(dr) else (sr if len(sr) else dr)

    # Approximate player ICC on leading PCs (ANOVA residualization by regime)
    pcs = data["pcs"]
    y = data["y"]
    players = data["meta"]["player"].to_numpy()
    iccs = []
    for k in range(min(5, pcs.shape[1])):
        x = pcs[:, k]
        # residualize regime means
        xr = x.copy()
        for g in np.unique(y):
            m = y == g
            xr[m] -= x[m].mean()
        # player variance / (player + residual)
        df = pd.DataFrame({"x": xr, "player": players})
        means = df.groupby("player")["x"].transform("mean")
        ss_player = float(np.sum((means - means.mean()) ** 2))
        ss_resid = float(np.sum((df["x"] - means) ** 2))
        iccs.append(ss_player / (ss_player + ss_resid + 1e-12))
    iccs = np.asarray(iccs)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    parts = ax.violinplot([sp, between], positions=[1, 2], showmeans=False, showmedians=True, widths=0.7)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor([COLORS["same"], COLORS["diff_reg"]][i])
        body.set_alpha(0.55)
        body.set_edgecolor(COLORS["ink"])
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        if key in parts:
            parts[key].set_color(COLORS["ink"])
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Within player", "Between players"])
    ax.set_ylabel(r"Cosine similarity of $\widehat m_i(t)$")
    ax.set_title("Personalization geometry")
    ax.text(
        0.98, 0.98,
        f"medians: {np.median(sp):.3f} · {np.median(between):.3f}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=COLORS["muted"],
    )

    ax = axes[1]
    xs = np.arange(1, len(iccs) + 1)
    ax.bar(xs, iccs, color=COLORS["accent3"], width=0.7, alpha=0.85, edgecolor=COLORS["ink"], linewidth=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"PC{k}" for k in xs])
    ax.set_ylim(0, max(0.55, float(iccs.max()) + 0.08))
    ax.set_ylabel("Player ICC (within regime)")
    ax.set_title("Athlete-level share of PC variance")
    for x, v in zip(xs, iccs):
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=COLORS["muted"])

    fig.suptitle("Within- vs between-player structure of the latent memory table", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    stats = {
        "within_median": float(np.median(sp)),
        "between_median": float(np.median(between)),
        "same_regime_between_median": float(np.median(sr)) if len(sr) else None,
        "diff_regime_between_median": float(np.median(dr)) if len(dr) else None,
        "icc_pc": [float(v) for v in iccs],
        "n_within": int(len(sp)),
        "n_between": int(len(between)),
    }
    (OUT_DIR / "table_personalization.json").write_text(json.dumps(stats, indent=2))
    _save(fig, "fig_table_personalization")
    return stats


def fig_personalization3(data):
    """Legacy three-way contrast (appendix / sensitivity)."""
    _style()
    sp, sr, dr = _pair_cosines(data["z"], data["meta"].assign(regime=data["y"]))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    parts = ax.violinplot([sp, sr, dr], positions=[1, 2, 3], showmeans=False, showmedians=True, widths=0.75)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor([COLORS["same"], COLORS["same_reg"], COLORS["diff_reg"]][i])
        body.set_alpha(0.55)
        body.set_edgecolor(COLORS["ink"])
    for k in ("cbars", "cmins", "cmaxes", "cmedians"):
        if k in parts:
            parts[k].set_color(COLORS["ink"])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Same athlete", "Different athlete\nsame regime", "Different athlete\ndifferent regime"])
    ax.set_ylabel("Cosine similarity of $\\widehat m_i(t)$")
    ax.set_title("Personalization geometry of the latent-state table")
    meds = [np.median(sp), np.median(sr), np.median(dr)]
    ax.text(0.98, 0.98,
            f"medians: {meds[0]:.3f} · {meds[1]:.3f} · {meds[2]:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color=COLORS["muted"])
    # save stats
    stats = {
        "same_player_median": float(np.median(sp)),
        "diff_player_same_regime_median": float(np.median(sr)),
        "diff_player_diff_regime_median": float(np.median(dr)),
        "n_same": int(len(sp)),
        "n_same_reg": int(len(sr)),
        "n_diff_reg": int(len(dr)),
    }
    (OUT_DIR / "table_personalization3.json").write_text(json.dumps(stats, indent=2))
    _save(fig, "fig_table_personalization3")
    return stats


# ---------------------------------------------------------------------------
# Fig 4 — persistence with player bootstrap
# ---------------------------------------------------------------------------
def persistence_curve(z, meta, max_lag=10, n_boot=200, seed=0):
    """Lag in window steps (stride units). Player-level bootstrap for CI."""
    rng = np.random.default_rng(seed)
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    df = meta.copy()
    df["row"] = np.arange(len(df))
    players = df["player"].unique()
    lags = list(range(1, max_lag + 1))

    def _player_medians(player_list):
        out = {h: [] for h in lags}
        for p in player_list:
            sub = df[df["player"] == p].sort_values("end_date")
            idx = sub["row"].to_numpy()
            if len(idx) < 2:
                continue
            for h in lags:
                vals = []
                for a in range(len(idx) - h):
                    vals.append(float(zn[idx[a]] @ zn[idx[a + h]]))
                if vals:
                    out[h].append(float(np.median(vals)))
        return {h: (float(np.median(v)) if v else np.nan) for h, v in out.items()}

    point = _player_medians(players)
    boots = {h: [] for h in lags}
    for _ in range(n_boot):
        samp = rng.choice(players, size=len(players), replace=True)
        b = _player_medians(samp)
        for h in lags:
            if np.isfinite(b[h]):
                boots[h].append(b[h])
    rows = []
    for h in lags:
        arr = np.asarray(boots[h])
        rows.append({
            "lag": h,
            "median": point[h],
            "lo": float(np.quantile(arr, 0.025)) if len(arr) else np.nan,
            "hi": float(np.quantile(arr, 0.975)) if len(arr) else np.nan,
        })
    return pd.DataFrame(rows)


def fig_persistence(data):
    """Figure 4 — ρ_m(h) with player-bootstrap bands, 0.90 horizon and half-life."""
    _style()
    curve = persistence_curve(data["z"], data["meta"], max_lag=10, n_boot=200)
    curve.to_csv(OUT_DIR / "table_persistence_bootstrap.csv", index=False)

    med = curve["median"].to_numpy(dtype=float)
    lags = curve["lag"].to_numpy(dtype=float)
    # Exponential half-life: fit log(median) ≈ a - λ h on positive medians
    mask = np.isfinite(med) & (med > 0)
    coef = np.polyfit(lags[mask], np.log(med[mask]), 1)
    lam = -float(coef[0])
    half_life = float(np.log(2.0) / lam) if lam > 1e-8 else float("nan")
    half_life_days = half_life * 7.0  # stride ≈ 7 days

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.fill_between(curve["lag"], curve["lo"], curve["hi"], color=COLORS["accent"], alpha=0.18, label="95% player bootstrap")
    ax.plot(curve["lag"], curve["median"], color=COLORS["accent"], lw=2.0, marker="o", ms=4.5, label=r"Median $\widehat\rho_m(h)$")
    ax.axhline(0.90, color=COLORS["accent2"], ls="--", lw=1.1, label="0.90 reference")

    below = curve.loc[curve["median"] < 0.90, "lag"]
    hstar = int(below.iloc[0]) if len(below) else None
    if hstar is not None:
        ax.axvline(hstar, color=COLORS["muted"], ls=":", lw=1.0)
        ax.text(hstar + 0.15, 0.905, f"horizon $\approx$ {hstar}", fontsize=8, color=COLORS["muted"])

    if np.isfinite(half_life) and 1 <= half_life <= 12:
        ax.axvline(half_life, color=COLORS["accent3"], ls="-.", lw=1.1, label=fr"half-life $pprox$ {half_life:.1f} steps")
        y_hl = float(np.exp(np.polyval(coef, half_life)))
        ax.plot([half_life], [y_hl], marker="D", color=COLORS["accent3"], ms=5, zorder=5)

    ax.set_xlabel("Lag (window steps; stride ≈ 7 days)")
    ax.set_ylabel("Median cosine similarity")
    ax.set_ylim(0.75, 1.01)
    ax.set_xticks(list(curve["lag"]))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    title = "Temporal persistence of the latent-state table"
    if np.isfinite(half_life):
        title += fr" (half-life ≈ {half_life:.1f} steps ≈ {half_life_days:.0f} days)"
    ax.set_title(title)
    meta = {
        "first_lag_below_0.90": hstar,
        "half_life_steps": None if not np.isfinite(half_life) else round(half_life, 3),
        "half_life_days": None if not np.isfinite(half_life) else round(half_life_days, 2),
        "exp_lambda": round(lam, 5),
    }
    (OUT_DIR / "table_persistence_horizon.json").write_text(json.dumps(meta, indent=2))
    _save(fig, "fig_table_persistence")
    return curve


# ---------------------------------------------------------------------------
# Fig 5 — individual trajectories
# ---------------------------------------------------------------------------
def fig_trajectories(data, n_players=6):
    _style()
    meta = data["meta"].copy()
    pcs = data["pcs"]
    # pick players with many windows, diverse regimes
    counts = meta.groupby("player").size().sort_values(ascending=False)
    chosen = []
    seen_reg = set()
    for p, _ in counts.items():
        reg = int(meta.loc[meta["player"] == p, "team_season_label"].mode().iloc[0])
        if len(chosen) < n_players:
            if reg not in seen_reg or len(chosen) >= 4:
                chosen.append(p)
                seen_reg.add(reg)
        if len(chosen) >= n_players:
            break

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), sharex=False)
    axes = axes.ravel()
    for ax, p in zip(axes, chosen):
        m = meta["player"] == p
        sub = meta.loc[m].sort_values("end_date")
        idx = sub.index.to_numpy()
        t = sub["end_date"]
        ax.plot(t, pcs[idx, 1], color=COLORS["accent3"], lw=1.4, label="PC2")
        ax.plot(t, pcs[idx, 2], color=COLORS["accent"], lw=1.4, label="PC3")
        ax.plot(t, pcs[idx, 3], color=COLORS["accent2"], lw=1.2, label="PC4")
        team = sub["team"].iloc[0]
        season = int(sub["season"].iloc[0])
        ax.set_title(f"{team} {season}", fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Individual trajectories in the latent-state table (PC2–PC4)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_table_trajectories")


# ---------------------------------------------------------------------------
# Fig 6 — GAM-style smooths (residualize Team×Season + player, then spline)
# ---------------------------------------------------------------------------
def _smooth_xy(x, y, n_grid=80):
    """Player- and regime-residualized LOWESS-like cubic fit via bin means + spline."""
    from numpy.polynomial.polynomial import polyfit, polyval
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 80:
        return None
    # quantile bins
    qs = np.linspace(0, 1, 25)
    edges = np.unique(np.quantile(x, qs))
    if len(edges) < 6:
        return None
    xc, yc, se = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x <= b) if b == edges[-1] else (x >= a) & (x < b)
        if m.sum() < 15:
            continue
        xc.append(0.5 * (a + b))
        yc.append(y[m].mean())
        se.append(y[m].std(ddof=1) / np.sqrt(m.sum()))
    xc, yc, se = map(np.asarray, (xc, yc, se))
    # smooth polynomial on bin means
    coef = polyfit(xc, yc, deg=min(3, len(xc) - 1))
    grid = np.linspace(np.quantile(x, 0.05), np.quantile(x, 0.95), n_grid)
    return grid, polyval(grid, coef), xc, yc, se


def _residualize(y, meta):
    """Remove Team×Season fixed means and player means (two-way demeaning)."""
    df = meta.copy()
    df["y"] = y
    df["reg"] = df["team"].astype(str) + "-" + df["season"].astype(str)
    y1 = df["y"] - df.groupby("reg")["y"].transform("mean")
    # player demean on residuals
    df["y1"] = y1
    y2 = df["y1"] - df.groupby("player")["y1"].transform("mean")
    return y2.to_numpy()


def fig_gamm(data):
    """Prefer mgcv::bam partial smooths when exported curves exist."""
    curves_path = OUT_DIR / "gamm_mgcv_curves.csv"
    if curves_path.exists():
        _style()
        import pandas as _pd
        curves = _pd.read_csv(curves_path)
        summary_path = OUT_DIR / "gamm_mgcv_summary.csv"
        summary = _pd.read_csv(summary_path) if summary_path.exists() else None
        panels = [
            ("PC2_sleep", "Sleep quality", "PC2"),
            ("PC3_ctl28", "CTL28", "PC3"),
            ("PC4_acwr", "ACWR", "PC4"),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
        for ax, (model, xlab, ylab) in zip(axes, panels):
            sub = curves[curves["model"] == model].sort_values("x")
            ax.fill_between(sub["x"], sub["lo"], sub["hi"], color=COLORS["accent"], alpha=0.18)
            ax.plot(sub["x"], sub["fit"], color=COLORS["accent"], lw=2.0)
            ax.axhline(0, color=COLORS["grid"], lw=0.8)
            ax.set_xlabel(xlab)
            ax.set_ylabel(f"{ylab} (mgcv partial effect)")
            ax.set_title(f"{ylab} ∼ {xlab}")
            if summary is not None and (summary["model"] == model).any():
                edf = float(summary.loc[summary["model"] == model, "edf"].iloc[0])
                ax.text(0.04, 0.96, f"EDF={edf:.2f}; mgcv::bam", transform=ax.transAxes,
                        va="top", fontsize=8, color=COLORS["muted"])
        fig.suptitle("mgcv GAMM partial smooths (Team×Season + player RE; raw $x$)", fontweight="bold", y=1.03)
        fig.tight_layout()
        _save(fig, "fig_table_gamm")
        return
    _style()
    names = data["interpret_names"]
    interp = data["interpret"]
    pcs = data["pcs"]
    meta = data["meta"]

    targets = [
        ("PC2", 1, "internal_sleep_quality", "Sleep quality"),
        ("PC3", 2, "internal_ctl28", "CTL28"),
        ("PC4", 3, "internal_acwr", "ACWR"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.5))
    stats_rows = []
    for ax, (pc_name, pc_idx, feat, label) in zip(axes, targets):
        if feat not in names:
            ax.set_visible(False)
            continue
        j = names.index(feat)
        x_raw = interp[:, j]
        y_raw = pcs[:, pc_idx]
        # residualize both
        x = _residualize(x_raw, meta)
        y = _residualize(y_raw, meta)
        mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(x_raw)
        # for display use raw x on axis but residualized relationship approximated
        # Better: residualize y only, keep x as physiological scale
        y_r = _residualize(y_raw, meta)
        sm = _smooth_xy(x_raw[mask], y_r[mask])
        ax.scatter(x_raw[mask][::8], y_r[mask][::8], s=4, alpha=0.12, c=COLORS["muted"], edgecolors="none")
        if sm is not None:
            grid, fit, xc, yc, se = sm
            ax.fill_between(xc, yc - 1.96 * se, yc + 1.96 * se, color=COLORS["accent"], alpha=0.2)
            ax.plot(grid, fit, color=COLORS["accent"], lw=2.0)
            # rough R2 of bin means
            from numpy.polynomial.polynomial import polyval, polyfit
            coef = polyfit(xc, yc, deg=min(3, len(xc) - 1))
            yhat = polyval(xc, coef)
            ss_res = np.sum((yc - yhat) ** 2)
            ss_tot = np.sum((yc - yc.mean()) ** 2) + 1e-12
            r2 = 1 - ss_res / ss_tot
        else:
            r2 = float("nan")
        # partial corr for footnote
        from memory_reps.ladder3_partial import _partial_within_regime, _pearson
        r = _pearson(pcs[:, pc_idx], x_raw)
        rp = _partial_within_regime(pcs[:, pc_idx], x_raw, data["y"])
        ax.set_xlabel(label)
        ax.set_ylabel(f"{pc_name} (regime+player residual)")
        ax.set_title(f"{pc_name} vs {label}")
        ax.text(0.04, 0.96, f"$r$={r:.2f}; partial={rp:.2f}", transform=ax.transAxes,
                va="top", fontsize=8, color=COLORS["muted"])
        stats_rows.append({"pc": pc_name, "feature": feat, "r": r, "partial_r": rp, "smooth_r2_bins": r2})
    fig.suptitle("Smooth associations after regime and player adjustment", fontweight="bold", y=1.03)
    fig.tight_layout()
    pd.DataFrame(stats_rows).to_csv(OUT_DIR / "table_gamm_summary.csv", index=False)
    _save(fig, "fig_table_gamm")


# ---------------------------------------------------------------------------
# Fig 7 — variance decomposition
# ---------------------------------------------------------------------------
def fig_variance(data):
    _style()
    meta = data["meta"].copy()
    pcs = data["pcs"][:, :5]
    # ANOVA-style SS decomposition: total, Team×Season, player within regime, residual
    rows = []
    for k in range(5):
        y = pcs[:, k]
        df = meta.copy()
        df["y"] = y
        df["reg"] = df["team"].astype(str) + "-" + df["season"].astype(str)
        mu = y.mean()
        sst = np.sum((y - mu) ** 2)
        # regime means
        reg_mean = df.groupby("reg")["y"].transform("mean")
        ss_reg = np.sum((reg_mean - mu) ** 2)
        # player means within residualized
        df["y_r"] = y - reg_mean
        play_mean = df.groupby("player")["y_r"].transform("mean")
        ss_player = np.sum(play_mean ** 2)
        ss_resid = np.sum((df["y_r"] - play_mean) ** 2)
        rows.append({
            "PC": k + 1,
            "regime_share": ss_reg / sst,
            "player_share": ss_player / sst,
            "residual_share": ss_resid / sst,
            "icc_approx": ss_player / (ss_player + ss_resid),
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_DIR / "table_variance_shares.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    x = np.arange(1, 6)
    r = tab["regime_share"].to_numpy()
    p = tab["player_share"].to_numpy()
    e = tab["residual_share"].to_numpy()
    ax.bar(x, r, color=COLORS["accent2"], label="Team×Season", width=0.65)
    ax.bar(x, p, bottom=r, color=COLORS["accent"], label="Player (within regime)", width=0.65)
    ax.bar(x, e, bottom=r + p, color=COLORS["grid"], label="Residual within player", width=0.65)
    ax.set_xticks(x)
    ax.set_xticklabels([f"PC{k}" for k in x])
    ax.set_ylabel("Share of total sum of squares")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Variance decomposition of the latent-state table")
    for i, row in tab.iterrows():
        ax.text(row["PC"], 1.02, f"ICC≈{row['icc_approx']:.2f}", ha="center", fontsize=7, color=COLORS["muted"])
    _save(fig, "fig_table_variance")
    return tab


# ---------------------------------------------------------------------------
# Fig 8 — incremental value vs classical summaries
# ---------------------------------------------------------------------------
def fig_incremental(data):
    _style()
    names = data["interpret_names"]
    interp = data["interpret"]
    z = data["z"]
    meta = data["meta"]
    pcs = data["pcs"][:, :5]

    def col(name):
        return interp[:, names.index(name)] if name in names else None

    # Classical memory summaries only — never include the outcome channel (no leakage).
    load_names = [n for n in ["internal_daily_load", "internal_atl", "internal_ctl28", "internal_acwr"]
                  if n in names]
    wellness_pool = [n for n in ["internal_fatigue", "internal_sleep_quality", "internal_readiness",
                                 "internal_stress", "internal_soreness"]
                     if n in names]
    outcomes = [n for n in ["internal_fatigue", "internal_sleep_quality", "internal_readiness"]
                if n in names]

    # Build next-window outcome within player by lagging 1 window step
    df = meta.copy()
    df["row"] = np.arange(len(df))
    results = []
    for oname in outcomes:
        y_all = np.full(len(df), np.nan)
        feat = col(oname)
        for p, sub in df.groupby("player"):
            sub = sub.sort_values("end_date")
            idx = sub["row"].to_numpy()
            if len(idx) < 3:
                continue
            # predict feature at next window from state at current
            y_all[idx[:-1]] = feat[idx[1:]]
        # predictors: load summaries + other wellness (exclude outcome itself)
        classical_names = load_names + [w for w in wellness_pool if w != oname]
        mask = np.isfinite(y_all)
        for cname in classical_names:
            mask &= np.isfinite(col(cname))
        if mask.sum() < 200:
            continue

        Xc = np.column_stack([col(c)[mask] for c in classical_names])
        Xl = pcs[mask]
        Xb = np.column_stack([Xc, Xl])
        y = y_all[mask]
        groups = meta.loc[mask, "player"].to_numpy()

        gss = GroupShuffleSplit(n_splits=8, test_size=0.25, random_state=42)
        for model_name, X in [("classical", Xc), ("latent_PCs", Xl), ("combined", Xb)]:
            scores = []
            for tr, te in gss.split(X, y, groups):
                reg = Ridge(alpha=1.0)
                reg.fit(X[tr], y[tr])
                scores.append(r2_score(y[te], reg.predict(X[te])))
            results.append({
                "outcome": oname.replace("internal_", ""),
                "model": model_name,
                "r2_mean": float(np.mean(scores)),
                "r2_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
                "n": int(mask.sum()),
                "n_classical_features": len(classical_names),
            })
    res = pd.DataFrame(results)
    res.to_csv(OUT_DIR / "table_incremental_value.csv", index=False)

    if res.empty:
        print("incremental: no outcomes")
        return res

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    outcomes_u = list(res["outcome"].unique())
    models = ["classical", "latent_PCs", "combined"]
    model_colors = {"classical": COLORS["accent2"], "latent_PCs": COLORS["accent3"], "combined": COLORS["accent"]}
    width = 0.25
    for i, m in enumerate(models):
        xs = np.arange(len(outcomes_u)) + (i - 1) * width
        sub = res[res["model"] == m].set_index("outcome").reindex(outcomes_u)
        ax.errorbar(xs, sub["r2_mean"], yerr=1.96 * sub["r2_se"], fmt="o",
                    color=model_colors[m], label=m, ms=6, capsize=3)
    ax.axhline(0, color=COLORS["grid"], lw=1)
    ax.set_xticks(np.arange(len(outcomes_u)))
    ax.set_xticklabels([o.replace("_", " ") for o in outcomes_u])
    ax.set_ylabel("Held-out $R^2$ (player-grouped splits)")
    ax.set_title("Incremental value of the latent-state table vs classical summaries")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, "fig_table_incremental")
    return res


def main():
    print("Loading latent-state table…")
    data = load_table()
    fig_pipeline()
    fig_pca(data)
    stats = fig_personalization(data)
    print("personalization", stats)
    stats3 = fig_personalization3(data)
    print("personalization3", stats3)
    curve = fig_persistence(data)
    print("persistence\n", curve.head())
    fig_trajectories(data)
    fig_gamm(data)
    tab = fig_variance(data)
    print("variance\n", tab)
    inc = fig_incremental(data)
    print("incremental\n", inc)
    print("Done. Figures in", FIG_DIR)


if __name__ == "__main__":
    main()
