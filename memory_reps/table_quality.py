#!/usr/bin/env python3
"""
Latent Memory Table Quality (Q) and six-property scoring.

A latent memory table is
    T = { m̂_i(t), Σ̂_i(t) }
validated by six empirical properties — not by Transformer accuracy alone.

Q is a transparent equal-weight mean of normalized property scores in [0,1].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.make_table_validation_figs import _pair_cosines, load_table
from memory_reps.sim.estimators import classical_summaries, pca_lagged

OUT = Path(__file__).resolve().parent / "outputs"
FIG = Path(__file__).resolve().parent / "paper" / "figures"


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def score_structure(M: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, chance: float = 0.25) -> dict:
    clf = LogisticRegression(max_iter=500)
    clf.fit(M[train], y[train])
    acc = float(accuracy_score(y[test], clf.predict(M[test])))
    # kNN purity on test
    knn = NearestNeighbors(n_neighbors=min(15, max(2, len(test) // 10)))
    knn.fit(M[test])
    idx = knn.kneighbors(return_distance=False)
    purity = float(np.mean([np.mean(y[test][row] == y[test][i]) for i, row in enumerate(idx)]))
    s = _clip01((acc - chance) / (1.0 - chance))
    return {"structure_acc": acc, "structure_knn": purity, "S_structure": s}


def score_personalization(M: np.ndarray, meta: pd.DataFrame, y: np.ndarray) -> dict:
    sp, sr, dr = _pair_cosines(M, meta.assign(regime=y), min_lag_steps=2)
    # contrast same-athlete vs cross-regime (primary), and vs same-regime (strict)
    gap_cross = float(np.median(sp) - np.median(dr))
    gap_reg = float(np.median(sp) - np.median(sr))
    # map gap_cross in ~[0,1] assuming typical range up to ~1
    s = _clip01(gap_cross)
    return {
        "pers_same": float(np.median(sp)),
        "pers_same_reg": float(np.median(sr)),
        "pers_diff_reg": float(np.median(dr)),
        "pers_gap_cross": gap_cross,
        "pers_gap_regime": gap_reg,
        "S_personalization": s,
    }


def score_persistence(M: np.ndarray, meta: pd.DataFrame, max_lag: int = 10) -> dict:
    zn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    df = meta.copy()
    df["row"] = np.arange(len(df))
    rhos = []
    for h in range(1, max_lag + 1):
        vals = []
        for p, sub in df.groupby("player"):
            sub = sub.sort_values("end_date")
            idx = sub["row"].to_numpy()
            if len(idx) <= h:
                continue
            for a in range(len(idx) - h):
                vals.append(float(zn[idx[a]] @ zn[idx[a + h]]))
        rhos.append(float(np.median(vals)) if vals else np.nan)
    rhos = np.asarray(rhos, dtype=float)
    # area under decay relative to perfect persistence (=1)
    auc = float(np.nanmean(rhos))
    # horizon: first lag < 0.9
    below = np.where(rhos < 0.90)[0]
    horizon = int(below[0] + 1) if len(below) else max_lag
    s = _clip01(auc)
    return {"persist_auc": auc, "persist_horizon": horizon, "persist_rho": rhos.tolist(), "S_persistence": s}


def score_interpretability(M: np.ndarray, interpret: np.ndarray, names: list[str], y: np.ndarray, top_k: int = 8) -> dict:
    from memory_reps.ladder3_partial import _partial_within_regime, _pearson

    pcs = PCA(n_components=min(4, M.shape[1]), random_state=42).fit_transform(StandardScaler().fit_transform(M))
    rows = []
    for d in range(pcs.shape[1]):
        for j, name in enumerate(names):
            r = _pearson(pcs[:, d], interpret[:, j])
            rp = _partial_within_regime(pcs[:, d], interpret[:, j], y)
            rows.append({"pc": d + 1, "feature": name, "partial_r": rp, "r": r})
    df = pd.DataFrame(rows)
    df["abs_partial"] = df["partial_r"].abs()
    top = df.nlargest(top_k, "abs_partial")
    mean_abs = float(top["abs_partial"].mean()) if len(top) else 0.0
    s = _clip01(mean_abs / 0.6)  # partial |r|=0.6 → score 1
    return {"interp_mean_abs_partial": mean_abs, "interp_top": top.to_dict("records"), "S_interpretability": s}


def score_robustness(unc_path: Path | None = None, ensemble_sim_median: float | None = None) -> dict:
    if unc_path and unc_path.exists():
        u = pd.read_csv(unc_path)
        ens = float(u["ensemble_similarity"].median())
        # lower uncertainty relative to scale: use 1/(1+median tr)
        tr = float(u["state_uncertainty"].median())
        s = _clip01(0.5 * ens + 0.5 * (1.0 / (1.0 + tr / 5.0)))
        return {"rob_ensemble_sim": ens, "rob_tr_median": tr, "S_robustness": s}
    if ensemble_sim_median is not None:
        return {"rob_ensemble_sim": ensemble_sim_median, "S_robustness": _clip01(ensemble_sim_median)}
    return {"rob_ensemble_sim": np.nan, "S_robustness": 0.5}  # neutral if unknown


def score_reusability(M: np.ndarray, interpret: np.ndarray, names: list[str], meta: pd.DataFrame) -> dict:
    def col(n):
        return interpret[:, names.index(n)]

    load_names = [n for n in ["internal_daily_load", "internal_atl", "internal_ctl28", "internal_acwr"] if n in names]
    wellness = [n for n in ["internal_fatigue", "internal_sleep_quality", "internal_readiness", "internal_stress", "internal_soreness"] if n in names]
    outcomes = [n for n in ["internal_fatigue", "internal_sleep_quality", "internal_readiness"] if n in names]
    pcs = PCA(n_components=min(5, M.shape[1]), random_state=0).fit_transform(M)
    df = meta.copy()
    df["row"] = np.arange(len(df))
    gains = []
    r2_lat = []
    r2_cls = []
    r2_comb = []
    for oname in outcomes:
        y_all = np.full(len(df), np.nan)
        feat = col(oname)
        for _, sub in df.groupby("player"):
            sub = sub.sort_values("end_date")
            idx = sub["row"].to_numpy()
            if len(idx) < 3:
                continue
            y_all[idx[:-1]] = feat[idx[1:]]
        classical = load_names + [w for w in wellness if w != oname]
        mask = np.isfinite(y_all)
        for c in classical:
            mask &= np.isfinite(col(c))
        if mask.sum() < 200:
            continue
        Xc = np.column_stack([col(c)[mask] for c in classical])
        Xl = pcs[mask]
        Xb = np.column_stack([Xc, Xl])
        y = y_all[mask]
        groups = meta.loc[mask, "player"].to_numpy()
        gss = GroupShuffleSplit(n_splits=5, test_size=0.25, random_state=0)

        def mean_r2(X):
            sc = []
            for tr, te in gss.split(X, y, groups):
                reg = Ridge(alpha=1.0)
                reg.fit(X[tr], y[tr])
                sc.append(r2_score(y[te], reg.predict(X[te])))
            return float(np.mean(sc))

        rc, rl, rb = mean_r2(Xc), mean_r2(Xl), mean_r2(Xb)
        r2_cls.append(rc)
        r2_lat.append(rl)
        r2_comb.append(rb)
        gains.append(rb - rc)
    s = _clip01(np.mean([max(0, g) for g in gains]) / 0.2) if gains else 0.0  # +0.2 R² → 1
    # also reward absolute latent utility
    s = _clip01(0.5 * s + 0.5 * _clip01(float(np.mean(r2_lat)) if r2_lat else 0.0))
    return {
        "reuse_r2_classical": float(np.mean(r2_cls)) if r2_cls else np.nan,
        "reuse_r2_latent": float(np.mean(r2_lat)) if r2_lat else np.nan,
        "reuse_r2_combined": float(np.mean(r2_comb)) if r2_comb else np.nan,
        "reuse_gain": float(np.mean(gains)) if gains else np.nan,
        "S_reusability": s,
    }


def compute_Q(scores: dict) -> float:
    keys = [
        "S_structure",
        "S_personalization",
        "S_persistence",
        "S_interpretability",
        "S_robustness",
        "S_reusability",
    ]
    vals = [scores[k] for k in keys if k in scores and np.isfinite(scores[k])]
    return float(np.mean(vals)) if vals else float("nan")


def evaluate_table(
    name: str,
    M: np.ndarray,
    data: dict,
    unc_path: Path | None = None,
    robustness_default: float | None = None,
) -> dict:
    meta = data["meta"]
    y = data["y"]
    train, test = data["train_idx"], data["test_idx"]
    out = {"table": name}
    out.update(score_structure(M, y, train, test))
    out.update(score_personalization(M, meta, y))
    out.update(score_persistence(M, meta))
    out.update(score_interpretability(M, data["interpret"], data["interpret_names"], y))
    if unc_path:
        out.update(score_robustness(unc_path))
    else:
        out.update(score_robustness(None, ensemble_sim_median=robustness_default))
    out.update(score_reusability(M, data["interpret"], data["interpret_names"], meta))
    out["Q"] = compute_Q(out)
    return out


def main():
    print("Loading SoccerMon latent table…")
    data = load_table()
    # Learned table: use ensemble mean if available else z
    unc_dir = OUT / "uncertainty"
    if (unc_dir / "ensemble_states.npz").exists():
        m_bar = np.load(unc_dir / "ensemble_states.npz")["m_bar"]
        learned = m_bar
        print("Using ensemble mean states")
    else:
        learned = data["z"]

    # Classical baseline from windows
    from memory_reps.windows import load_windows
    from memory_reps.config import PoCConfig

    bundle = load_windows(OUT)
    cfg = PoCConfig()
    X_vals = bundle["X"][..., : cfg.n_value_channels]
    classical = classical_summaries(X_vals)
    pca_z, _ = pca_lagged(X_vals, d=32)

    rows = []
    rows.append(
        evaluate_table(
            "learned_transformer_ensemble",
            learned,
            data,
            unc_path=unc_dir / "uncertainty_table.csv",
        )
    )
    rows.append(evaluate_table("classical_summaries", classical, data, robustness_default=0.55))
    rows.append(evaluate_table("pca_lagged", pca_z, data, robustness_default=0.60))

    df = pd.DataFrame(rows)
    keep = [
        "table",
        "Q",
        "S_structure",
        "S_personalization",
        "S_persistence",
        "S_interpretability",
        "S_robustness",
        "S_reusability",
        "structure_acc",
        "pers_same",
        "pers_same_reg",
        "pers_diff_reg",
        "persist_auc",
        "persist_horizon",
        "interp_mean_abs_partial",
        "reuse_r2_classical",
        "reuse_r2_latent",
        "reuse_r2_combined",
        "reuse_gain",
        "rob_ensemble_sim",
    ]
    out = df[[c for c in keep if c in df.columns]]
    out_path = OUT / "table_quality_Q.csv"
    out.to_csv(out_path, index=False)
    (OUT / "table_quality_Q.json").write_text(out.to_json(orient="records", indent=2))
    print(out.to_string(index=False))
    print("wrote", out_path)

    # Radar-like bar figure
    import matplotlib.pyplot as plt
    import matplotlib as mpl

    mpl.rcParams.update({"font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 140})
    props = ["S_structure", "S_personalization", "S_persistence", "S_interpretability", "S_robustness", "S_reusability"]
    labels = ["Structure", "Personalization", "Persistence", "Interpretability", "Robustness", "Reusability"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(props))
    width = 0.25
    colors = ["#0b6e4f", "#b45309", "#1d4e89"]
    for i, (_, row) in enumerate(out.iterrows()):
        vals = [row[p] for p in props]
        ax.bar(x + (i - 1) * width, vals, width=width, label=row["table"].replace("_", " "), color=colors[i % 3])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Property score $S_j\\in[0,1]$")
    ax.set_title("Latent Memory Table Quality: six-property profile")
    ax.legend(frameon=False, fontsize=8)
    for i, (_, row) in enumerate(out.iterrows()):
        ax.text(0.02, 0.95 - 0.08 * i, f"Q({row['table'].split('_')[0]})={row['Q']:.3f}",
                transform=ax.transAxes, fontsize=8, color=colors[i % 3])
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_table_quality_Q.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote fig_table_quality_Q")


if __name__ == "__main__":
    main()
