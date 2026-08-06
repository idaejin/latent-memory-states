#!/usr/bin/env python3
"""Main manuscript figures 1–9 for the latent memory table paper."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse, FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.windows import load_windows

OUT = Path(__file__).resolve().parent / "outputs"
FIG = Path(__file__).resolve().parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "ink": "#1c1c1c",
    "muted": "#5c5c5c",
    "accent": "#0b6e4f",
    "accent2": "#b45309",
    "accent3": "#1d4e89",
    "grid": "#d9d9d4",
    "same": "#0b6e4f",
    "between": "#b45309",
    "team": "#b45309",
    "season": "#1d4e89",
    "player": "#0b6e4f",
    "resid": "#c8c8c2",
}
REGIME = ["#0b6e4f", "#1d4e89", "#b45309", "#9b2226"]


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
        fig.savefig(FIG / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _box(ax, xy, w, h, text, fc, fontsize=8.6):
    ax.add_patch(
        FancyBboxPatch(
            xy,
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            linewidth=1.1,
            facecolor=fc,
            edgecolor=COLORS["ink"],
        )
    )
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=COLORS["ink"],
    )


def load_table():
    bundle = load_windows(OUT)
    emb = np.load(OUT / "embeddings.npz")
    z = emb["z"]
    y = emb["y"]
    meta = pd.DataFrame(
        [json.loads(l) for l in (OUT / "windows_meta.jsonl").read_text().splitlines() if l.strip()]
    )
    meta["end_date"] = pd.to_datetime(meta["end_date"])
    meta["player"] = meta["player_key"]
    meta["team"] = meta["team"].astype(str)
    meta["season"] = meta["season"].astype(str)
    zs = StandardScaler().fit_transform(z)
    pca = PCA(n_components=min(8, z.shape[1]), random_state=42)
    pcs = pca.fit_transform(zs)
    return {
        "z": z,
        "pcs": pcs,
        "pca": pca,
        "y": y,
        "meta": meta,
        "test_idx": emb["test_idx"],
        "train_idx": emb["train_idx"],
    }


# ----- Fig 1 -----
def fig1_pipeline():
    _style()
    fig, ax = plt.subplots(figsize=(10.0, 2.35))
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 2.35)
    ax.axis("off")
    boxes = [
        (0.20, 0.55, 2.05, 1.25, "28-day history\n$H_{i,t}$", "#e8f0ec"),
        (2.75, 0.55, 2.15, 1.25, "Memory operator\n$\\widehat{\\mathcal{M}}_\\theta$", "#e7eef6"),
        (
            5.40,
            0.45,
            2.35,
            1.45,
            "Latent memory table\n$\\mathcal{T}=\\{\\widehat m_i(t),\\widehat\\Sigma_i(t)\\}$",
            "#f7efe4",
        ),
        (8.20, 0.55, 1.60, 1.25, "Statistical\nanalysis", "#f3e8e8"),
    ]
    for b in boxes:
        _box(ax, (b[0], b[1]), b[2], b[3], b[4], b[5])
    for x0, x1 in [(2.25, 2.75), (4.90, 5.40), (7.75, 8.20)]:
        ax.annotate(
            "",
            xy=(x1, 1.15),
            xytext=(x0, 1.15),
            arrowprops=dict(arrowstyle="->", color=COLORS["ink"], lw=1.5),
        )
    ax.set_title("Latent memory tables as the scientific object", loc="left", fontweight="bold")
    _save(fig, "fig_table_pipeline")


# ----- Fig 2 -----
def fig2_pca(data):
    _style()
    idx = data["test_idx"]
    pcs = data["pcs"][idx]
    y = data["y"][idx]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    labels = ["TeamA–2020", "TeamA–2021", "TeamB–2020", "TeamB–2021"]
    for g in range(4):
        m = y == g
        ax.scatter(
            pcs[m, 0],
            pcs[m, 1],
            s=10,
            alpha=0.35,
            c=REGIME[g],
            label=labels[g],
            edgecolors="none",
        )
        if m.sum() > 5:
            mu = pcs[m, :2].mean(axis=0)
            cov = np.cov(pcs[m, 0], pcs[m, 1])
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals, vecs = vals[order], vecs[:, order]
            theta = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
            w, h = 2 * np.sqrt(np.maximum(vals, 1e-8))
            ax.add_patch(
                Ellipse(
                    xy=mu,
                    width=w,
                    height=h,
                    angle=theta,
                    facecolor="none",
                    edgecolor=REGIME[g],
                    lw=1.6,
                )
            )
            ax.scatter([mu[0]], [mu[1]], c=REGIME[g], s=60, marker="X", zorder=5)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Geometry of the latent-state table (held-out)")
    _save(fig, "fig_table_pca")


def _pair_cosines(z, meta, y, max_pairs=4000, seed=0, min_lag_steps=2):
    rng = np.random.default_rng(seed)
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    players = meta["player"].to_numpy()
    dates = pd.to_datetime(meta["end_date"]).to_numpy()
    n = len(z)
    within, between = [], []
    for p in np.unique(players):
        idx = np.where(players == p)[0]
        if len(idx) < 2:
            continue
        idx = idx[np.argsort(dates[idx])]
        for a in range(len(idx)):
            for b in range(a + min_lag_steps, len(idx)):
                within.append(float(zn[idx[a]] @ zn[idx[b]]))
    for _ in range(max_pairs):
        a, b = rng.integers(0, n, size=2)
        if players[a] == players[b]:
            continue
        between.append(float(zn[a] @ zn[b]))
    return np.asarray(within), np.asarray(between)


# ----- Fig 3 -----
def fig3_personalization(data):
    _style()
    within, between = _pair_cosines(data["z"], data["meta"], data["y"])
    pcs = data["pcs"]
    y = data["y"]
    players = data["meta"]["player"].to_numpy()
    iccs = []
    for k in range(5):
        x = pcs[:, k].copy()
        for g in np.unique(y):
            m = y == g
            x[m] -= x[m].mean()
        means = pd.Series(x).groupby(players).transform("mean").to_numpy()
        ss_p = float(np.sum((means - means.mean()) ** 2))
        ss_e = float(np.sum((x - means) ** 2))
        iccs.append(ss_p / (ss_p + ss_e + 1e-12))
    iccs = np.asarray(iccs)

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    parts = ax.violinplot([within, between], positions=[1, 2], showmeans=False, showmedians=True, widths=0.7)
    for i, body in enumerate(parts["bodies"]):
        body.set_facecolor([COLORS["same"], COLORS["between"]][i])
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
        0.98,
        0.98,
        f"medians: {np.median(within):.3f} · {np.median(between):.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8,
        color=COLORS["muted"],
    )

    ax = axes[1]
    xs = np.arange(1, 6)
    ax.bar(xs, iccs, color=COLORS["accent3"], width=0.7, alpha=0.85, edgecolor=COLORS["ink"], lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"PC{k}" for k in xs])
    ax.set_ylim(0, max(0.55, float(iccs.max()) + 0.08))
    ax.set_ylabel("Player ICC (within regime)")
    ax.set_title("Athlete-level share of PC variance")
    for x, v in zip(xs, iccs):
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=COLORS["muted"])

    fig.suptitle(
        "Within- vs between-player structure of the latent memory table",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    (OUT / "table_personalization.json").write_text(
        json.dumps(
            {
                "within_median": float(np.median(within)),
                "between_median": float(np.median(between)),
                "icc_pc": [float(v) for v in iccs],
            },
            indent=2,
        )
    )
    _save(fig, "fig_table_personalization")


def _persistence_curve(z, meta, max_lag=10, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    df = meta.copy()
    df["row"] = np.arange(len(df))
    players = df["player"].unique()
    lags = list(range(1, max_lag + 1))

    def player_medians(plist):
        out = {h: [] for h in lags}
        for p in plist:
            sub = df[df["player"] == p].sort_values("end_date")
            idx = sub["row"].to_numpy()
            if len(idx) < 2:
                continue
            for h in lags:
                vals = [float(zn[idx[a]] @ zn[idx[a + h]]) for a in range(len(idx) - h)]
                if vals:
                    out[h].append(float(np.median(vals)))
        return {h: (float(np.median(v)) if v else np.nan) for h, v in out.items()}

    point = player_medians(players)
    boots = {h: [] for h in lags}
    for _ in range(n_boot):
        samp = rng.choice(players, size=len(players), replace=True)
        b = player_medians(samp)
        for h in lags:
            if np.isfinite(b[h]):
                boots[h].append(b[h])
    rows = []
    for h in lags:
        arr = np.asarray(boots[h])
        rows.append(
            {
                "lag": h,
                "median": point[h],
                "lo": float(np.quantile(arr, 0.025)) if len(arr) else np.nan,
                "hi": float(np.quantile(arr, 0.975)) if len(arr) else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ----- Fig 4 -----
def fig4_persistence(data):
    _style()
    curve = _persistence_curve(data["z"], data["meta"])
    curve.to_csv(OUT / "table_persistence_bootstrap.csv", index=False)
    med = curve["median"].to_numpy(float)
    lags = curve["lag"].to_numpy(float)
    mask = np.isfinite(med) & (med > 0)
    coef = np.polyfit(lags[mask], np.log(med[mask]), 1)
    lam = -float(coef[0])
    half_life = float(np.log(2.0) / lam) if lam > 1e-8 else float("nan")
    half_days = half_life * 7.0

    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.fill_between(curve["lag"], curve["lo"], curve["hi"], color=COLORS["accent"], alpha=0.18, label="95% player bootstrap")
    ax.plot(
        curve["lag"],
        curve["median"],
        color=COLORS["accent"],
        lw=2.0,
        marker="o",
        ms=4.5,
        label=r"Median $\widehat\rho_m(h)$",
    )
    ax.axhline(0.90, color=COLORS["accent2"], ls="--", lw=1.1, label="0.90 reference")
    below = curve.loc[curve["median"] < 0.90, "lag"]
    hstar = int(below.iloc[0]) if len(below) else None
    if hstar is not None:
        ax.axvline(hstar, color=COLORS["muted"], ls=":", lw=1.0)
        ax.text(hstar + 0.15, 0.905, f"horizon ≈ {hstar}", fontsize=8, color=COLORS["muted"])
    if np.isfinite(half_life) and 1 <= half_life <= 14:
        ax.axvline(half_life, color=COLORS["accent3"], ls="-.", lw=1.1, label=f"half-life ≈ {half_life:.1f} steps")
        y_hl = float(np.exp(np.polyval(coef, half_life)))
        ax.plot([half_life], [y_hl], marker="D", color=COLORS["accent3"], ms=5, zorder=5)
    ax.set_xlabel("Lag (window steps; stride ≈ 7 days)")
    ax.set_ylabel("Median cosine similarity")
    ax.set_ylim(0.75, 1.01)
    ax.set_xticks(list(curve["lag"]))
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    title = "Temporal persistence of the latent-state table"
    if np.isfinite(half_life):
        title += f" (half-life ≈ {half_life:.1f} steps ≈ {half_days:.0f} days)"
    ax.set_title(title)
    (OUT / "table_persistence_horizon.json").write_text(
        json.dumps(
            {
                "first_lag_below_0.90": hstar,
                "half_life_steps": None if not np.isfinite(half_life) else round(half_life, 3),
                "half_life_days": None if not np.isfinite(half_life) else round(half_days, 2),
            },
            indent=2,
        )
    )
    _save(fig, "fig_table_persistence")


# ----- Fig 5 -----
def fig5_variance(data):
    _style()
    meta = data["meta"].copy()
    pcs = data["pcs"][:, :5]
    rows = []
    for k in range(5):
        y = pcs[:, k]
        df = meta.copy()
        df["y"] = y
        mu = y.mean()
        sst = float(np.sum((y - mu) ** 2))
        team_mean = df.groupby("team")["y"].transform("mean")
        ss_team = float(np.sum((team_mean - mu) ** 2))
        # season within team
        df["y_t"] = y - team_mean
        season_mean = df.groupby(["team", "season"])["y_t"].transform("mean")
        ss_season = float(np.sum(season_mean**2))
        df["y_ts"] = df["y_t"] - season_mean
        play_mean = df.groupby("player")["y_ts"].transform("mean")
        ss_player = float(np.sum(play_mean**2))
        ss_resid = float(np.sum((df["y_ts"] - play_mean) ** 2))
        rows.append(
            {
                "PC": k + 1,
                "team": ss_team / sst,
                "season": ss_season / sst,
                "player": ss_player / sst,
                "residual": ss_resid / sst,
            }
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "table_variance_shares_4way.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y_pos = np.arange(5)
    left = np.zeros(5)
    parts = [
        ("player", COLORS["player"], "Player"),
        ("team", COLORS["team"], "Team"),
        ("season", COLORS["season"], "Season"),
        ("residual", COLORS["resid"], "Residual"),
    ]
    for key, color, label in parts:
        vals = tab[key].to_numpy()
        ax.barh(y_pos, vals, left=left, color=color, edgecolor=COLORS["ink"], linewidth=0.4, height=0.65, label=label)
        # annotate non-tiny segments
        for i, (l0, v) in enumerate(zip(left, vals)):
            if v >= 0.08:
                ax.text(l0 + v / 2, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if key != "residual" else COLORS["ink"])
        left = left + vals
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"PC{k}" for k in range(1, 6)])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("Share of total sum of squares")
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Variance decomposition of the latent memory table")
    _save(fig, "fig_table_variance")


# ----- Fig 6 -----
def fig6_gamm():
    _style()
    curves = pd.read_csv(OUT / "gamm_mgcv_curves.csv")
    panels = [
        ("PC2_sleep", "Sleep quality", "PC2"),
        ("PC3_ctl28", "CTL28", "PC3"),
        ("PC4_acwr", "ACWR", "PC4"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.4), sharey=False)
    for ax, (model, xlab, ylab) in zip(axes, panels):
        sub = curves[curves["model"] == model].sort_values("x")
        ax.fill_between(sub["x"], sub["lo"], sub["hi"], color=COLORS["accent"], alpha=0.18)
        ax.plot(sub["x"], sub["fit"], color=COLORS["accent"], lw=2.0)
        ax.axhline(0, color=COLORS["grid"], lw=0.8)
        ax.set_xlabel(xlab)
        ax.set_ylabel(f"{ylab} (partial effect)")
        ax.set_title(f"{ylab} ∼ {xlab}")
    fig.suptitle("GAMM partial smooths with 95% bands (player RE excluded)", fontsize=11, fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig_table_gamm_mgcv")


# ----- Fig 7 -----
def fig7_window_sensitivity():
    _style()
    # Window misspecification under a known true memory horizon.
    # We use the robust scenario framework outputs (scenario_C) instead of the legacy pilot.
    sim_path = Path(__file__).resolve().parent / "sim" / "outputs" / "scenario_C" / "summary.csv"
    df = pd.read_csv(sim_path)

    # True memory horizon W0=28; answer "why W=28?"
    sub = df[(df["W0"] == 28) & (df["Method"] == "transformer")].copy()

    # Prefer the exponential memory generator (dgp_scenario == "A") if present.
    if (sub["dgp_scenario"] == "A").any():
        sub = sub[sub["dgp_scenario"] == "A"]

    # Mean quality and an error bar proxy (Q_se from the simulation summary).
    g = sub.groupby("Window").agg(Q_mean=("Q_mean", "mean"), Q_se=("Q_se", "mean")).reset_index()

    # Property profile at each fitted window W.
    props = [
        "Recoverability_mean",
        "Personalization_mean",
        "Persistence_mean",
        "Interpretability_mean",
        "Stability_mean",
        "Reusability_mean",
    ]
    pg = sub.groupby("Window")[props].mean().reset_index()

    want = [7, 14, 28, 42]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax = axes[0]
    xs, ys, es = [], [], []
    for w in want:
        row = g[g["Window"] == w]
        if len(row):
            xs.append(w)
            ys.append(float(row["Q_mean"].iloc[0]))
            es.append(float(row["Q_se"].iloc[0]) if "Q_se" in row.columns else 0.0)
    ax.errorbar(xs, ys, yerr=es, fmt="-o", color=COLORS["accent"], lw=2, ms=6, capsize=3)
    if 28 in xs:
        ax.axvline(28, color=COLORS["accent2"], ls="--", lw=1.0, label="nominal $W=28$")
    ax.set_xticks(want)
    ax.set_xlabel("Fitted window length $W$")
    ax.set_ylabel(r"$Q(\mathcal{T})$")
    ax.set_title("Table quality vs window")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    # radar-like grouped bars for available W
    avail = sorted(pg["Window"].unique().tolist())
    x = np.arange(len(props))
    width = 0.8 / max(len(avail), 1)
    for i, w in enumerate(avail):
        vals = pg.loc[pg["Window"] == w, props].iloc[0].to_numpy()
        ax.bar(x + i * width, vals, width=width, label=f"$W={w}$", alpha=0.85)
    ax.set_xticks(x + width * (len(avail) - 1) / 2)
    ax.set_xticklabels(["Recov.", "Pers.", "Temp.", "Interp.", "Stab.", "Reuse"], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Property score $S_j$")
    ax.set_title(r"Property profile ($W_0=28$ sims)")
    ax.legend(frameon=False, fontsize=7, ncol=2)

    fig.suptitle("Why $W=28$? Window sensitivity under a known memory horizon", fontsize=11, fontweight="bold", y=1.02)
    fig.tight_layout()
    g.to_csv(OUT / "table_window_sensitivity_Q.csv", index=False)
    _save(fig, "fig_table_window_sensitivity")


# ----- Fig 8 -----
def fig8_uncertainty(data):
    _style()
    unc = np.load(OUT / "uncertainty" / "ensemble_states.npz")
    pcs = unc["pcs_bar"]
    pcs_sd = unc["pcs_sd"]
    meta = data["meta"].copy()
    # pick 2 players with dense coverage on test-ish dates
    meta["row"] = np.arange(len(meta))
    counts = meta.groupby("player").size().sort_values(ascending=False)
    players = list(counts.index[:2])

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.0))
    for ax, player, color in zip(axes, players, [COLORS["accent"], COLORS["accent3"]]):
        sub = meta[meta["player"] == player].sort_values("end_date")
        idx = sub["row"].to_numpy()
        xy = pcs[idx][:, [1, 2]]  # PC2–PC3
        rad = np.sqrt(pcs_sd[idx][:, 1] ** 2 + pcs_sd[idx][:, 2] ** 2)
        rad = 0.35 * rad / (np.nanmedian(rad) + 1e-8)  # scale for display
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.2, alpha=0.7, zorder=1)
        for (x, y), r in zip(xy, rad):
            ax.add_patch(
                Ellipse(
                    (x, y),
                    width=2 * r,
                    height=2 * r,
                    facecolor=color,
                    edgecolor=COLORS["ink"],
                    alpha=0.25,
                    lw=0.6,
                    zorder=2,
                )
            )
        ax.scatter(xy[:, 0], xy[:, 1], s=18, c=color, edgecolors=COLORS["ink"], lw=0.4, zorder=3)
        # date labels at ends
        d0, d1 = sub["end_date"].iloc[0], sub["end_date"].iloc[-1]
        ax.annotate(d0.strftime("%Y-%m"), xy=xy[0], fontsize=7, color=COLORS["muted"])
        ax.annotate(d1.strftime("%Y-%m"), xy=xy[-1], fontsize=7, color=COLORS["muted"])
        short = str(player)[-6:]
        ax.set_title(f"Player …{short}")
        ax.set_xlabel("PC2")
        ax.set_ylabel("PC3")
    fig.suptitle(
        r"Uncertainty ellipses on latent trajectories (radius $\propto$ ensemble SD)",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save(fig, "fig_unc_ellipses")


# ----- Fig 9 -----
def fig9_trajectories(data):
    _style()
    meta = data["meta"].copy()
    pcs = data["pcs"]
    meta["row"] = np.arange(len(meta))
    counts = meta.groupby("player").size().sort_values(ascending=False)
    players = list(counts.index[:2])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    colors = [COLORS["accent"], COLORS["accent2"]]
    for player, color, marker in zip(players, colors, ["o", "s"]):
        sub = meta[meta["player"] == player].sort_values("end_date")
        idx = sub["row"].to_numpy()
        xy = pcs[idx][:, [1, 2]]
        ax.plot(xy[:, 0], xy[:, 1], color=color, lw=1.5, alpha=0.85)
        ax.scatter(xy[:, 0], xy[:, 1], s=28, c=color, marker=marker, edgecolors=COLORS["ink"], lw=0.4, label=f"…{str(player)[-6:]}")
        for (x, y), d in zip(xy[:: max(1, len(xy) // 5)], sub["end_date"].iloc[:: max(1, len(xy) // 5)]):
            ax.text(x, y, d.strftime("%m/%y"), fontsize=6.5, color=COLORS["muted"])
    ax.set_xlabel("PC2")
    ax.set_ylabel("PC3")
    ax.legend(frameon=False, fontsize=8, title="Player")
    ax.set_title("Latent trajectories in PC2–PC3 (longitudinal table rows)")
    _save(fig, "fig_table_trajectories")


def main():
    print("Loading table…")
    data = load_table()
    fig1_pipeline()
    fig2_pca(data)
    fig3_personalization(data)
    fig4_persistence(data)
    fig5_variance(data)
    fig6_gamm()
    fig7_window_sensitivity()
    fig8_uncertainty(data)
    fig9_trajectories(data)
    print("Done →", FIG)


if __name__ == "__main__":
    main()
