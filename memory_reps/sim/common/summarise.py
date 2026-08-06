"""Aggregate finished replicate CSVs — never reruns simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .io import load_finished_frame
from .paths import OUTPUT_DIR
from .scoring import METRIC_COLUMNS

SCORE_COLS = [
    "Recoverability",
    "Personalization",
    "Persistence",
    "Interpretability",
    "Stability",
    "Reusability",
    "Q",
    "Runtime",
]


def summarise_scenario(scenario: str, out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or (OUTPUT_DIR / scenario)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_finished_frame(scenario)
    raw_path = out_dir / "all_replicates.csv"
    raw.to_csv(raw_path, index=False)

    if raw.empty:
        summ = pd.DataFrame()
        summ_path = out_dir / "summary.csv"
        summ.to_csv(summ_path, index=False)
        return raw_path, summ_path

    group_keys = [c for c in ["Scenario", "cell_id", "Method", "Window", "Dimension", "W0", "sigma_tau", "regime_mode", "dgp_scenario"] if c in raw.columns]
    rows = []
    for key, g in raw.groupby(group_keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        rec = dict(zip(group_keys, key))
        rec["n_mc"] = int(g["Replicate"].nunique()) if "Replicate" in g else len(g)
        for m in SCORE_COLS:
            if m not in g:
                continue
            vals = pd.to_numeric(g[m], errors="coerce")
            rec[f"{m}_mean"] = float(vals.mean())
            rec[f"{m}_se"] = float(vals.std(ddof=1) / np.sqrt(vals.notna().sum())) if vals.notna().sum() > 1 else 0.0
        rows.append(rec)
    summ = pd.DataFrame(rows)
    summ_path = out_dir / "summary.csv"
    summ.to_csv(summ_path, index=False)
    return raw_path, summ_path


def main_for(scenario: str, argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=f"Summarise finished replicates for {scenario}")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    raw_path, summ_path = summarise_scenario(scenario, args.out)
    print(f"wrote {raw_path}")
    print(f"wrote {summ_path}")
