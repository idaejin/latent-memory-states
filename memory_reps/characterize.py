"""Statistical characterization of SoccerMon latent memory states.

Variance-component sketch for leading PCs (Team×Season fixed; player random).
Requires statsmodels. Does not invent results — writes computed tables only.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

OUT = Path(__file__).resolve().parent / "outputs"


def main(n_pcs: int = 5):
    emb = np.load(OUT / "embeddings.npz", allow_pickle=True)
    # Expected keys vary; be defensive
    keys = list(emb.keys())
    print("embeddings keys:", keys)
    M = emb["z"] if "z" in emb else emb["m"] if "m" in emb else emb[keys[0]]
    meta_path = OUT / "windows_meta.jsonl"
    rows = [json.loads(l) for l in meta_path.read_text().splitlines() if l.strip()]
    meta = pd.DataFrame(rows)
    if len(meta) != len(M):
        print(f"WARN: meta {len(meta)} vs M {len(M)}; truncating to min")
    pca = PCA(n_components=n_pcs, random_state=0)
    PC = pca.fit_transform(M)
    print("var explained:", pca.explained_variance_ratio_.tolist())

    df = meta.copy()
    n = min(len(df), len(PC))
    df = df.iloc[:n].reset_index(drop=True)
    PC = PC[:n]
    for k in range(n_pcs):
        df[f"PC{k+1}"] = PC[:, k]
    if "player_key" in df.columns and "player" not in df.columns:
        df["player"] = df["player_key"]

    try:
        import statsmodels.formula.api as smf
    except ImportError:
        print("statsmodels not available; writing PCA only")
        out = {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "note": "Install statsmodels for mixed models",
        }
        (OUT / "characterize_pca.json").write_text(json.dumps(out, indent=2))
        return

    # Standardize column names if needed
    colmap = {}
    for c in df.columns:
        cl = c.lower()
        if cl in {"team", "team_name"}:
            colmap[c] = "team"
        if cl in {"season", "season_year"}:
            colmap[c] = "season"
        if cl in {"player_id", "athlete_id", "subject", "player"}:
            colmap[c] = "player"
    df = df.rename(columns=colmap)
    need = {"team", "season", "player"}
    if not need.issubset(df.columns):
        print("missing columns", df.columns.tolist())
        (OUT / "characterize_pca.json").write_text(
            json.dumps(
                {
                    "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                    "columns": df.columns.tolist(),
                    "note": "Could not find team/season/player for mixed model",
                },
                indent=2,
            )
        )
        return

    results = []
    for k in range(1, n_pcs + 1):
        formula = f"PC{k} ~ C(team) * C(season)"
        try:
            md = smf.mixedlm(formula, df, groups=df["player"])
            mdf = md.fit(reml=True, method="lbfgs")
            ve = float(mdf.cov_re.iloc[0, 0])
            sig2 = float(mdf.scale)
            icc = ve / (ve + sig2) if (ve + sig2) > 0 else float("nan")
            results.append(
                {
                    "PC": k,
                    "var_player": ve,
                    "var_resid": sig2,
                    "icc": icc,
                    "n_obs": int(mdf.nobs),
                    "converged": bool(mdf.converged),
                }
            )
            print(f"PC{k}: ICC={icc:.3f}")
        except Exception as e:
            results.append({"PC": k, "error": str(e)})
            print(f"PC{k} failed: {e}")

    pd.DataFrame(results).to_csv(OUT / "characterize_variance_components.csv", index=False)
    (OUT / "characterize_pca.json").write_text(
        json.dumps({"explained_variance_ratio": pca.explained_variance_ratio_.tolist()}, indent=2)
    )
    print("wrote characterize_variance_components.csv")


if __name__ == "__main__":
    main()
