"""Embedding diagnostics: geometry, player consistency, interpretability correlations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    import matplotlib.pyplot as plt

    HAS_MPL = True
except Exception:
    # External-drive / AppleDouble installs can break matplotlib style loading.
    plt = None  # type: ignore
    HAS_MPL = False


LABEL_NAMES = {
    0: "TeamA-2020",
    1: "TeamA-2021",
    2: "TeamB-2020",
    3: "TeamB-2021",
}


def run_diagnostics(bundle: dict, memory_states: np.ndarray, out_dir: Path) -> dict:
    """
    Diagnostics on latent memory states m_{i,t}.

    Parameter `memory_states` is the matrix of latent memory representations
    (historically also called embeddings in code/files).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    embeddings = memory_states  # implementation alias
    y = bundle["y"]
    meta = pd.DataFrame(bundle["meta"])
    interpret = bundle["interpret"]
    interpret_names = bundle["interpret_names"]

    report: dict = {}

    # --- PCA geometry of latent memory states, colored by Team×Season ---
    pca = PCA(n_components=min(8, embeddings.shape[1]), random_state=42)
    z_pca = pca.fit_transform(StandardScaler().fit_transform(embeddings))
    report["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()

    if HAS_MPL:
        fig, ax = plt.subplots(figsize=(7, 5))
        for lab, name in LABEL_NAMES.items():
            m = y == lab
            if not m.any():
                continue
            ax.scatter(z_pca[m, 0], z_pca[m, 1], s=12, alpha=0.55, label=name)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Latent memory states (PCA) by Team × Season")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "pca_team_season.png", dpi=150)
        plt.close(fig)

    # silhouette vs Team×Season (structure exists?)
    if len(np.unique(y)) > 1 and embeddings.shape[0] > len(np.unique(y)):
        report["silhouette_team_season"] = float(
            silhouette_score(embeddings, y, metric="euclidean", sample_size=min(3000, len(y)))
        )
    else:
        report["silhouette_team_season"] = None

    # --- Player temporal consistency of latent memory states ---
    z_norm = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8, None)
    player_sims = []
    for player, idx in meta.groupby("player_key").indices.items():
        idx = np.asarray(list(idx))
        if len(idx) < 2:
            continue
        G = z_norm[idx] @ z_norm[idx].T
        tri = G[np.triu_indices(len(idx), k=1)]
        player_sims.append({"player_key": player, "n_windows": int(len(idx)), "mean_cosine": float(tri.mean())})
    player_df = pd.DataFrame(player_sims)
    player_df.to_csv(out_dir / "player_consistency.csv", index=False)
    report["player_mean_cosine_median"] = float(player_df["mean_cosine"].median()) if len(player_df) else None
    report["player_mean_cosine_mean"] = float(player_df["mean_cosine"].mean()) if len(player_df) else None

    # between-player baseline: random pairs
    rng = np.random.default_rng(42)
    if len(embeddings) >= 4:
        i = rng.integers(0, len(embeddings), size=2000)
        j = rng.integers(0, len(embeddings), size=2000)
        same = meta["player_key"].to_numpy()[i] == meta["player_key"].to_numpy()[j]
        i, j = i[~same], j[~same]
        between = (z_norm[i] * z_norm[j]).sum(axis=1).mean() if len(i) else None
        report["between_player_mean_cosine"] = float(between) if between is not None else None

    # --- kNN purity by player and by team-season ---
    k = min(15, max(2, len(embeddings) // 50))
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(embeddings)
    neigh = nn.kneighbors(return_distance=False)[:, 1:]  # drop self
    player_ids = meta["player_key"].to_numpy()
    team_season = y
    player_purity = np.mean([np.mean(player_ids[neigh[i]] == player_ids[i]) for i in range(len(embeddings))])
    ts_purity = np.mean([np.mean(team_season[neigh[i]] == team_season[i]) for i in range(len(embeddings))])
    report["knn_player_purity"] = float(player_purity)
    report["knn_team_season_purity"] = float(ts_purity)
    report["knn_k"] = k

    # --- Correlate embedding dims / PCs with interpret summaries ---
    corr_rows = []
    z_use = z_pca[:, : min(4, z_pca.shape[1])]
    for d in range(z_use.shape[1]):
        for j, name in enumerate(interpret_names):
            col = interpret[:, j]
            mask = np.isfinite(col)
            if mask.sum() < 30:
                continue
            r = float(np.corrcoef(z_use[mask, d], col[mask])[0, 1])
            corr_rows.append({"pc": f"PC{d+1}", "feature": name, "pearson_r": r, "n": int(mask.sum())})
    corr_df = pd.DataFrame(corr_rows)
    if len(corr_df):
        corr_df["abs_r"] = corr_df["pearson_r"].abs()
        corr_df = corr_df.sort_values("abs_r", ascending=False)
        corr_df.drop(columns=["abs_r"]).to_csv(out_dir / "embedding_interpret_correlations.csv", index=False)
        report["top_interpret_correlations"] = corr_df.head(15).drop(columns=["abs_r"]).to_dict(orient="records")
    else:
        report["top_interpret_correlations"] = []

    if HAS_MPL and len(corr_df):
        pivot = corr_df.pivot(index="feature", columns="pc", values="pearson_r")
        fig, ax = plt.subplots(figsize=(6, max(4, 0.35 * len(pivot))))
        im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="coolwarm", vmin=-0.6, vmax=0.6)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(list(pivot.columns))
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(list(pivot.index), fontsize=8)
        ax.set_title("Latent memory state PCs vs hand-crafted summaries")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        fig.savefig(fig_dir / "pc_interpret_heatmap.png", dpi=150)
        plt.close(fig)

    report["matplotlib_available"] = HAS_MPL
    report["scientific_object"] = "latent_memory_state"
    (out_dir / "diagnostics_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown(report, out_dir / "diagnostics_report.md")
    return report


def _write_markdown(report: dict, path: Path) -> None:
    lines = [
        "# Latent memory state diagnostics",
        "",
        "Evaluation ladder step 1–3 on latent memory states \(m_{i,t}\) "
        "(Team×Season structure, player consistency, interpretability).",
        "",
        f"- Silhouette (Team×Season): **{report.get('silhouette_team_season')}**",
        f"- Within-player mean cosine (median): **{report.get('player_mean_cosine_median')}**",
        f"- Between-player mean cosine: **{report.get('between_player_mean_cosine')}**",
        f"- kNN player purity (k={report.get('knn_k')}): **{report.get('knn_player_purity')}**",
        f"- kNN Team×Season purity: **{report.get('knn_team_season_purity')}**",
        "",
        "## Top PC–summary correlations for \(m\)",
        "",
    ]
    for row in report.get("top_interpret_correlations", [])[:12]:
        lines.append(f"- {row['pc']} vs `{row['feature']}`: r={row['pearson_r']:.3f} (n={row['n']})")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
