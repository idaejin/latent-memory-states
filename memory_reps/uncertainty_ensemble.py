#!/usr/bin/env python3
"""
Uncertainty for the latent memory-state table.

Paper-1 scope:
  - multi-seed encoder ensemble (fixed player split)
  - orthogonal Procrustes alignment to a reference
  - per-row mean state, covariance summary, ensemble similarity
  - mask-perturbation sensitivity on a frozen encoder
  - coverage-linked uncertainty diagnostics

Does NOT claim coordinate-wise SEs without alignment.
Full measurement-error propagation → Paper 2.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.config import PoCConfig
from memory_reps.model import MemoryTransformer, day_padding_mask_from_channels
from memory_reps.train import WindowDataset, encode_all, evaluate, player_grouped_split, set_seed
from memory_reps.windows import apply_channel_stats_to_windows, fit_channel_stats_from_windows, load_windows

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
}


def _style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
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


# ---------------------------------------------------------------------------
# Training one ensemble member (fixed split)
# ---------------------------------------------------------------------------
def train_one_seed(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    cfg: PoCConfig,
    seed: int,
    epochs: int,
) -> tuple[np.ndarray, float, MemoryTransformer]:
    set_seed(seed)
    device = torch.device(cfg.device)
    ds = WindowDataset(X, y)
    train_loader = DataLoader(Subset(ds, train_idx.tolist()), batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(Subset(ds, test_idx.tolist()), batch_size=cfg.batch_size, shuffle=False)

    model = MemoryTransformer(
        n_input=cfg.n_input_channels,
        n_classes=cfg.n_classes,
        embed_dim=cfg.embed_dim,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        ff_dim=cfg.ff_dim,
        dropout=cfg.dropout,
        max_len=cfg.window_days + 8,
    ).to(device)

    counts = np.bincount(y[train_idx], minlength=cfg.n_classes).astype(np.float64)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_acc = -1.0
    best_state = None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            pad = day_padding_mask_from_channels(xb, cfg.n_value_channels)
            opt.zero_grad(set_to_none=True)
            _, logits = model(xb, key_padding_mask=pad)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        metrics = evaluate(model, test_loader, device, cfg.n_value_channels, cfg.n_classes)
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  seed={seed} epoch={epoch:02d} test_acc={metrics['accuracy']:.3f}", flush=True)

    model.load_state_dict(best_state)
    z, _, _ = encode_all(model, ds, device, cfg.n_value_channels, cfg.batch_size)
    return z.astype(np.float32), float(best_acc), model


def procrustes_align(Z: np.ndarray, Z_ref: np.ndarray) -> tuple[np.ndarray, float]:
    """Align Z to Z_ref via centering + orthogonal Procrustes. Returns aligned Z and correlation."""
    A = Z - Z.mean(axis=0, keepdims=True)
    B = Z_ref - Z_ref.mean(axis=0, keepdims=True)
    R, _ = orthogonal_procrustes(A, B)
    A_al = A @ R
    # restore ref mean so all live in same affine frame
    A_al = A_al + Z_ref.mean(axis=0, keepdims=True)
    num = np.sum((A_al - A_al.mean(0)) * (B))
    den = np.sqrt(np.sum((A_al - A_al.mean(0)) ** 2) * np.sum(B**2)) + 1e-12
    return A_al.astype(np.float32), float(num / den)


def subspace_principal_angles(Z_a: np.ndarray, Z_b: np.ndarray, k: int = 5) -> float:
    """Mean principal angle (radians) between top-k PC subspaces."""
    Ua = PCA(n_components=k, random_state=0).fit(Z_a).components_.T
    Ub = PCA(n_components=k, random_state=0).fit(Z_b).components_.T
    _, s, _ = np.linalg.svd(Ua.T @ Ub)
    s = np.clip(s, -1, 1)
    return float(np.mean(np.arccos(s)))


# ---------------------------------------------------------------------------
# Ensemble
# ---------------------------------------------------------------------------
def run_ensemble(
    n_seeds: int = 10,
    epochs: int = 15,
    split_seed: int = 42,
    out_dir: Path | None = None,
) -> dict:
    out = out_dir or (OUT / "uncertainty")
    out.mkdir(parents=True, exist_ok=True)
    cfg = PoCConfig(out_dir=OUT, epochs=epochs, seed=split_seed)
    bundle = load_windows(OUT)
    X_raw, y, meta = bundle["X"], bundle["y"], bundle["meta"]
    train_idx, test_idx = player_grouped_split(meta, seed=split_seed)
    stats = fit_channel_stats_from_windows(X_raw, train_idx, cfg.n_value_channels)
    X = apply_channel_stats_to_windows(X_raw, stats, cfg.n_value_channels)

    seeds = list(range(n_seeds))
    Z_list = []
    accs = []
    models = []
    t0 = time.time()
    for s in seeds:
        print(f"=== ensemble seed {s} ===", flush=True)
        z, acc, model = train_one_seed(X, y, train_idx, test_idx, cfg, seed=1000 + s, epochs=epochs)
        Z_list.append(z)
        accs.append(acc)
        models.append(model)
        np.savez_compressed(out / f"z_seed{s}.npz", z=z, acc=acc, seed=1000 + s)

    Z_ref = Z_list[0]
    Z_aligned = [Z_ref]
    procrustes = [1.0]
    angles = [0.0]
    for s in range(1, n_seeds):
        Za, corr = procrustes_align(Z_list[s], Z_ref)
        Z_aligned.append(Za)
        procrustes.append(corr)
        angles.append(subspace_principal_angles(Z_list[s], Z_ref, k=5))
        print(f"Procrustes seed {s}→0: corr={corr:.4f}  mean_angle={angles[-1]:.4f}", flush=True)

    stack = np.stack(Z_aligned, axis=0)  # (B, N, d)
    m_bar = stack.mean(axis=0)
    # per-row covariance (B, N, d) → (N, d, d) — may be large; also summaries
    B, N, d = stack.shape
    # centered replicates
    centered = stack - m_bar[None, :, :]
    # trace and max eigenvalue approx via per-dim var (diagonal Σ for storage)
    var_diag = centered.var(axis=0, ddof=1)  # (N, d)
    state_uncertainty = var_diag.sum(axis=1)  # tr(Σ̂)
    max_sd = np.sqrt(var_diag.max(axis=1))
    # ensemble cosine similarity to mean
    def _cos(a, b):
        return np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)

    sims = np.stack([_cos(stack[b], m_bar) for b in range(B)], axis=0)
    ensemble_similarity = sims.mean(axis=0)

    # coverage from masks
    masks = X_raw[..., cfg.n_value_channels :]  # (N, W, p)
    coverage_fraction = masks.mean(axis=(1, 2))
    # channel-group coverage
    names = list(cfg.value_channels)
    # rough groups
    wellness_idx = [i for i, n in enumerate(names) if any(k in n for k in ("fatigue", "sleep", "stress", "soreness", "readiness"))]
    gps_idx = [i for i, n in enumerate(names) if "speed" in n or "acc" in n or "duration" in n]
    hr_idx = [i for i, n in enumerate(names) if "heart" in n]
    load_idx = [i for i, n in enumerate(names) if "load" in n or "match" in n]

    def cov_group(idxs):
        if not idxs:
            return np.zeros(N)
        return masks[..., idxs].mean(axis=(1, 2))

    # mask sensitivity on reference model
    mask_sens = mask_perturbation_sensitivity(
        models[0], X, cfg, n_value_channels=cfg.n_value_channels, n_pert=8, drop_frac=0.3, seed=0
    )

    meta_df = pd.DataFrame(meta)
    meta_df["end_date"] = pd.to_datetime(meta_df["end_date"])
    unc = pd.DataFrame(
        {
            "player_key": meta_df["player_key"],
            "team": meta_df["team"],
            "season": meta_df["season"],
            "end_date": meta_df["end_date"].astype(str),
            "state_uncertainty": state_uncertainty,
            "max_sd": max_sd,
            "ensemble_similarity": ensemble_similarity,
            "coverage_fraction": coverage_fraction,
            "cov_wellness": cov_group(wellness_idx),
            "cov_gps": cov_group(gps_idx),
            "cov_hr": cov_group(hr_idx),
            "cov_load": cov_group(load_idx),
            "mask_sensitivity": mask_sens,
        }
    )
    unc.to_csv(out / "uncertainty_table.csv", index=False)

    # mean state + PC projection of mean
    pca = PCA(n_components=min(8, d), random_state=0)
    pcs_bar = pca.fit_transform(m_bar)
    # PC uncertainty: project each replicate, then sd
    pcs_stack = np.stack([pca.transform(Z_aligned[b]) for b in range(B)], axis=0)
    pcs_sd = pcs_stack.std(axis=0, ddof=1)

    np.savez_compressed(
        out / "ensemble_states.npz",
        m_bar=m_bar,
        var_diag=var_diag,
        pcs_bar=pcs_bar,
        pcs_sd=pcs_sd,
        stack_aligned=stack.astype(np.float32),
        train_idx=train_idx,
        test_idx=test_idx,
        seeds=np.asarray([1000 + s for s in seeds]),
        explained_variance_ratio=pca.explained_variance_ratio_,
    )

    summary = {
        "n_seeds": n_seeds,
        "epochs": epochs,
        "split_seed": split_seed,
        "n_windows": int(N),
        "embed_dim": d,
        "test_acc_mean": float(np.mean(accs)),
        "test_acc_sd": float(np.std(accs, ddof=1)) if n_seeds > 1 else 0.0,
        "test_accs": accs,
        "procrustes_corr_mean": float(np.mean(procrustes[1:])) if n_seeds > 1 else 1.0,
        "procrustes_corrs": procrustes,
        "mean_principal_angle_mean": float(np.mean(angles[1:])) if n_seeds > 1 else 0.0,
        "state_uncertainty_median": float(np.median(state_uncertainty)),
        "ensemble_similarity_median": float(np.median(ensemble_similarity)),
        "corr_uncertainty_coverage": float(np.corrcoef(state_uncertainty, coverage_fraction)[0, 1]),
        "corr_uncertainty_mask_sens": float(np.corrcoef(state_uncertainty, mask_sens)[0, 1]),
        "elapsed_sec": round(time.time() - t0, 1),
        "note": "Coordinate-wise SEs only meaningful after Procrustes alignment; prefer tr(Σ), ensemble_similarity, mask_sensitivity.",
    }
    (out / "uncertainty_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return {"summary": summary, "unc": unc, "m_bar": m_bar, "pcs_bar": pcs_bar, "pcs_sd": pcs_sd, "meta": meta_df, "out": out}


@torch.no_grad()
def mask_perturbation_sensitivity(
    model: MemoryTransformer,
    X: np.ndarray,
    cfg: PoCConfig,
    n_value_channels: int,
    n_pert: int = 8,
    drop_frac: float = 0.3,
    seed: int = 0,
) -> np.ndarray:
    """
    For each window, randomly drop a fraction of observed mask bits, re-encode,
    measure mean cosine distance to the unperturbed state (higher = more fragile).
    """
    device = next(model.parameters()).device
    model.eval()
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    ds = WindowDataset(X, np.zeros(N, dtype=np.int64))
    Z0, _, _ = encode_all(model, ds, device, n_value_channels, cfg.batch_size)
    Z0n = Z0 / (np.linalg.norm(Z0, axis=1, keepdims=True) + 1e-12)

    dists = np.zeros((n_pert, N), dtype=np.float32)
    for p in range(n_pert):
        Xp = X.copy()
        masks = Xp[..., n_value_channels:].copy()
        vals = Xp[..., :n_value_channels].copy()
        observed = masks > 0.5
        drop = (rng.random(masks.shape) < drop_frac) & observed
        masks[drop] = 0.0
        vals[drop] = 0.0
        Xp[..., :n_value_channels] = vals
        Xp[..., n_value_channels:] = masks
        dsp = WindowDataset(Xp, np.zeros(N, dtype=np.int64))
        Zp, _, _ = encode_all(model, dsp, device, n_value_channels, cfg.batch_size)
        Zpn = Zp / (np.linalg.norm(Zp, axis=1, keepdims=True) + 1e-12)
        dists[p] = 1.0 - np.sum(Z0n * Zpn, axis=1)
    return dists.mean(axis=0)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_trajectories_bands(meta: pd.DataFrame, pcs_bar: np.ndarray, pcs_sd: np.ndarray, n_players: int = 4):
    _style()
    counts = meta.groupby("player_key").size().sort_values(ascending=False)
    chosen = counts.index[:n_players].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.2), sharex=False)
    axes = axes.ravel()
    pc_cols = [(1, "PC2", COLORS["accent3"]), (2, "PC3", COLORS["accent"]), (3, "PC4", COLORS["accent2"])]
    for ax, p in zip(axes, chosen):
        m = meta["player_key"] == p
        sub = meta.loc[m].sort_values("end_date")
        idx = sub.index.to_numpy()
        t = pd.to_datetime(sub["end_date"])
        for j, name, c in pc_cols:
            mu = pcs_bar[idx, j]
            sd = pcs_sd[idx, j]
            ax.fill_between(t, mu - 1.96 * sd, mu + 1.96 * sd, color=c, alpha=0.18)
            ax.plot(t, mu, color=c, lw=1.5, label=name)
        ax.set_title(f"{sub['team'].iloc[0]} {int(sub['season'].iloc[0])}", fontsize=9)
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle("Latent trajectories with ensemble uncertainty bands (aligned seeds)", fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, "fig_unc_trajectories")


def fig_uncertainty_heatmap(unc: pd.DataFrame, meta: pd.DataFrame):
    _style()
    # pick top players by n windows; show state_uncertainty over time as matrix
    df = unc.copy()
    df["end_date"] = pd.to_datetime(df["end_date"])
    top = df.groupby("player_key").size().sort_values(ascending=False).head(18).index
    df = df[df["player_key"].isin(top)].copy()
    # discretize dates to week
    df["week"] = df["end_date"].dt.to_period("W").astype(str)
    pivot = df.pivot_table(index="player_key", columns="week", values="state_uncertainty", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrBr", interpolation="nearest")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(p)[-12:] for p in pivot.index], fontsize=7)
    ax.set_xticks(range(0, pivot.shape[1], max(1, pivot.shape[1] // 10)))
    ax.set_xticklabels([pivot.columns[i] for i in ax.get_xticks().astype(int)], rotation=45, ha="right", fontsize=7)
    ax.set_title("Row-wise state uncertainty (tr $\\widehat\\Sigma$) over time")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02, label="tr($\\widehat\\Sigma_i(t)$)")
    fig.tight_layout()
    _save(fig, "fig_unc_heatmap")


def fig_uncertainty_vs_coverage(unc: pd.DataFrame):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
    specs = [
        ("coverage_fraction", "Overall mask coverage"),
        ("cov_gps", "GPS coverage"),
        ("cov_hr", "HR coverage"),
    ]
    for ax, (col, lab) in zip(axes, specs):
        x = unc[col].to_numpy()
        y = unc["state_uncertainty"].to_numpy()
        ax.scatter(x, y, s=4, alpha=0.15, c=COLORS["accent3"], edgecolors="none")
        # binned mean
        qs = np.linspace(0, 1, 12)
        edges = np.unique(np.quantile(x, qs))
        xc, yc = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (x >= a) & (x <= b)
            if m.sum() < 20:
                continue
            xc.append(0.5 * (a + b))
            yc.append(y[m].mean())
        if xc:
            ax.plot(xc, yc, color=COLORS["accent2"], lw=2.0)
        r = np.corrcoef(x, y)[0, 1]
        ax.set_xlabel(lab)
        ax.set_ylabel("tr($\\widehat\\Sigma$)")
        ax.set_title(f"$r$={r:.2f}")
    fig.suptitle("State uncertainty versus observation coverage", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig_unc_vs_coverage")


def fig_seed_stability(summary: dict, out: Path):
    _style()
    # load raw seeds if available for pairwise procrustes already in summary
    corrs = summary.get("procrustes_corrs", [])
    accs = summary.get("test_accs", [])
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))
    axes[0].bar(range(len(accs)), accs, color=COLORS["accent"], width=0.7)
    axes[0].axhline(np.mean(accs), color=COLORS["accent2"], ls="--", lw=1.2)
    axes[0].set_xlabel("Ensemble seed")
    axes[0].set_ylabel("Held-out regime accuracy")
    axes[0].set_title("Training variability")
    axes[1].bar(range(len(corrs)), corrs, color=COLORS["accent3"], width=0.7)
    axes[1].set_xlabel("Seed (aligned to seed 0)")
    axes[1].set_ylabel("Procrustes correlation")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Geometry stability after alignment")
    fig.suptitle("Ensemble stability of the latent-state table", fontweight="bold", y=1.03)
    fig.tight_layout()
    _save(fig, "fig_unc_seed_stability")


def make_figures(result: dict):
    fig_trajectories_bands(result["meta"], result["pcs_bar"], result["pcs_sd"])
    fig_uncertainty_heatmap(result["unc"], result["meta"])
    fig_uncertainty_vs_coverage(result["unc"])
    fig_seed_stability(result["summary"], result["out"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or (OUT / "uncertainty")

    if args.figures_only:
        summary = json.loads((out / "uncertainty_summary.json").read_text())
        unc = pd.read_csv(out / "uncertainty_table.csv")
        meta = unc.copy()
        meta["player_key"] = unc["player_key"]
        emb = np.load(out / "ensemble_states.npz")
        result = {
            "summary": summary,
            "unc": unc,
            "pcs_bar": emb["pcs_bar"],
            "pcs_sd": emb["pcs_sd"],
            "meta": meta,
            "out": out,
        }
        # need end_date as datetime-compatible already in unc
        make_figures(result)
        return

    result = run_ensemble(
        n_seeds=args.n_seeds,
        epochs=args.epochs,
        split_seed=args.split_seed,
        out_dir=out,
    )
    make_figures(result)


if __name__ == "__main__":
    main()
