#!/usr/bin/env python3
"""Export SoccerMon PC + physiology table for mgcv GAMM."""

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

from memory_reps.make_table_validation_figs import load_table

OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    data = load_table()
    unc = OUT / "uncertainty" / "ensemble_states.npz"
    M = np.load(unc)["m_bar"] if unc.exists() else data["z"]
    pcs = PCA(n_components=5, random_state=42).fit_transform(StandardScaler().fit_transform(M))
    meta = data["meta"].copy()
    names = data["interpret_names"]
    interp = data["interpret"]

    def col(name):
        if name not in names:
            return np.full(len(meta), np.nan)
        return interp[:, names.index(name)]

    df = pd.DataFrame(
        {
            "player": meta["player"].astype(str),
            "team": meta["team"].astype(str),
            "season": meta["season"].astype(int),
            "end_date": meta["end_date"].astype(str),
            "PC1": pcs[:, 0],
            "PC2": pcs[:, 1],
            "PC3": pcs[:, 2],
            "PC4": pcs[:, 3],
            "PC5": pcs[:, 4],
            "sleep": col("internal_sleep_quality"),
            "ctl28": col("internal_ctl28"),
            "atl": col("internal_atl"),
            "acwr": col("internal_acwr"),
            "fatigue": col("internal_fatigue"),
            "daily_load": col("internal_daily_load"),
        }
    )
    df["regime"] = df["team"] + "-" + df["season"].astype(str)
    path = OUT / "gamm_mgcv_input.csv"
    df.to_csv(path, index=False)
    print("wrote", path, "n=", len(df), "players=", df["player"].nunique())
    print(df[["sleep", "ctl28", "acwr"]].describe().round(3))


if __name__ == "__main__":
    main()
