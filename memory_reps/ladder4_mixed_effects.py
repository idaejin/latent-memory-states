#!/usr/bin/env python3
"""
Ladder 4: statistical probe — mixed-effects association of latent memory states
m_{i,t} with next-window wellness/load outcomes.

Uses MixedLM when statsmodels is available; otherwise falls back to player-demeaned OLS.
Inference remains statistical; latent memory states are frozen covariates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.windows import load_windows

try:
    import statsmodels.formula.api as smf

    HAS_SM = True
except Exception:
    HAS_SM = False


OUTCOMES = [
    "internal_fatigue",
    "internal_readiness",
    "internal_soreness",
    "internal_daily_load",
    "internal_acwr",
]


def _build_panel(emb_dir: Path) -> pd.DataFrame:
    bundle = load_windows(emb_dir if (emb_dir / "windows.npz").exists() else emb_dir.parent)
    emb = np.load(emb_dir / "embeddings.npz")
    z = emb["z"]
    meta = pd.DataFrame(bundle["meta"])
    interpret = bundle["interpret"]
    names = bundle["interpret_names"]

    # PCA of latent memory states as compact covariates (low-dim for MixedLM)
    pca = PCA(n_components=min(4, z.shape[1]), random_state=42)
    pcs = pca.fit_transform(StandardScaler().fit_transform(z))
    df = meta.copy()
    for i in range(pcs.shape[1]):
        df[f"pc{i+1}"] = pcs[:, i]
    for j, name in enumerate(names):
        df[name] = interpret[:, j]
    df["end_date"] = pd.to_datetime(df["end_date"])
    df = df.sort_values(["player_key", "end_date"]).reset_index(drop=True)

    # Next-window outcome within player (temporal association, not contemporaneous only)
    for col in OUTCOMES:
        if col in df.columns:
            df[f"next_{col}"] = df.groupby("player_key")[col].shift(-1)
    df.attrs["pca_var"] = pca.explained_variance_ratio_.tolist()
    return df


def _player_demeaned_r2(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict:
    sub = df.dropna(subset=[y_col] + x_cols + ["player_key"]).copy()
    if len(sub) < 50:
        return {"n": int(len(sub)), "r2_within": None}
    # within-player demean
    for c in [y_col] + x_cols:
        sub[c] = sub[c] - sub.groupby("player_key")[c].transform("mean")
    X = sub[x_cols].to_numpy()
    y = sub[y_col].to_numpy()
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    pred = model.predict(X)
    return {
        "n": int(len(sub)),
        "r2_within": float(r2_score(y, pred)),
        "coef": {c: float(v) for c, v in zip(x_cols, model.coef_)},
    }


def _mixedlm(df: pd.DataFrame, y_col: str, x_cols: list[str]) -> dict:
    sub = df.dropna(subset=[y_col] + x_cols + ["player_key"]).copy()
    # sanitize names for formula
    sub = sub.rename(columns={y_col: "y"})
    formula = "y ~ " + " + ".join(x_cols)
    try:
        md = smf.mixedlm(formula, sub, groups=sub["player_key"])
        res = md.fit(method="lbfgs", reml=True, maxiter=200)
        return {
            "n": int(len(sub)),
            "converged": bool(res.converged),
            "aic": float(res.aic) if res.aic is not None else None,
            "params": {k: float(v) for k, v in res.fe_params.items()},
            "pvalues": {k: float(v) for k, v in res.pvalues.items() if k in res.fe_params},
            "re_var": float(res.cov_re.iloc[0, 0]) if hasattr(res, "cov_re") else None,
        }
    except Exception as e:
        return {"n": int(len(sub)), "error": str(e)}


def run_ladder4(emb_dir: Path) -> dict:
    df = _build_panel(emb_dir)
    x_cols = [c for c in df.columns if c.startswith("pc")]
    results = {
        "backend": "statsmodels_MixedLM" if HAS_SM else "player_demeaned_ridge",
        "pca_explained_variance_ratio": df.attrs.get("pca_var"),
        "outcomes": {},
    }
    for outcome in OUTCOMES:
        y_col = f"next_{outcome}"
        if y_col not in df.columns:
            continue
        entry = {"within_ridge": _player_demeaned_r2(df, y_col, x_cols)}
        if HAS_SM:
            entry["mixedlm"] = _mixedlm(df, y_col, x_cols)
        results["outcomes"][outcome] = entry

    # Contemporaneous association (same window summary vs embedding) as sensitivity
    results["contemporaneous_within_ridge"] = {}
    for outcome in OUTCOMES:
        if outcome in df.columns:
            results["contemporaneous_within_ridge"][outcome] = _player_demeaned_r2(df, outcome, x_cols)

    out_path = emb_dir / "ladder4_mixed_effects.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_md(results, emb_dir / "ladder4_mixed_effects.md")
    return results


def _write_md(results: dict, path: Path) -> None:
    lines = [
        "# Ladder 4 — Statistical probe of latent memory states",
        "",
        f"Backend: `{results['backend']}`",
        "",
        "Frozen latent memory state PCs as covariates; player random intercept / within-player demeaning.",
        "Primary target: **next window** hand-crafted summary (temporal association).",
        "",
        "## Next-window within-player R²",
        "",
    ]
    for outcome, entry in results.get("outcomes", {}).items():
        wr = entry.get("within_ridge", {})
        lines.append(f"- `{outcome}`: R²_within={wr.get('r2_within')} (n={wr.get('n')})")
        if "mixedlm" in entry and "params" in entry["mixedlm"]:
            pv = entry["mixedlm"].get("pvalues", {})
            sig = [k for k, v in pv.items() if k != "Intercept" and v is not None and v < 0.05]
            lines.append(f"  - MixedLM p<0.05 fixed effects: {sig if sig else 'none'}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--emb-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "ssl",
    )
    args = p.parse_args()
    # also run on supervised baseline if requested path missing ssl
    print(json.dumps(run_ladder4(args.emb_dir), indent=2)[:2000])
