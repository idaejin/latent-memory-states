#!/usr/bin/env python3
"""
Compare Transformer / LSTM / linear encoders on the SoccerMon P/Q ladder.

All encoders share the same player-grouped split, train-only channel scaling,
window length W=28 and latent dimension d=32. The product compared is the
induced latent memory table, not architecture accuracy alone.
"""

from __future__ import annotations

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.config import PoCConfig
from memory_reps.make_table_validation_figs import load_table
from memory_reps.sim.estimators import classical_summaries, pca_lagged
from memory_reps.table_quality import evaluate_table
from memory_reps.train import train_encoder
from memory_reps.windows import load_windows

OUT = Path(__file__).resolve().parent / "outputs"
FIG = Path(__file__).resolve().parent / "paper" / "figures"
COMPARE = OUT / "encoder_compare"


def _train_one(encoder_type: str, bundle: dict, cfg: PoCConfig) -> dict:
    sub = COMPARE / encoder_type
    if sub.exists():
        shutil.rmtree(sub)
    sub.mkdir(parents=True, exist_ok=True)
    # share window artefacts with the subdir so downstream loaders stay simple
    for name in ("windows.npz", "windows_meta.jsonl", "windows_side.json"):
        src = OUT / name
        if src.exists():
            shutil.copy2(src, sub / name)
    cfg_e = replace(cfg, out_dir=sub)
    print(f"\n=== Training encoder={encoder_type} → {sub} ===")
    result = train_encoder(bundle, cfg_e, encoder_type=encoder_type)
    (sub / "encoder_backend.txt").write_text(encoder_type + "\n", encoding="utf-8")
    return result


def main() -> None:
    COMPARE.mkdir(parents=True, exist_ok=True)
    cfg = PoCConfig(out_dir=OUT, epochs=15, seed=42)
    print("Loading windows from", OUT)
    bundle = load_windows(OUT)

    # Always (re)train LSTM and linear; reuse main Transformer embeddings if present.
    for et in ("lstm", "linear"):
        _train_one(et, bundle, cfg)

    # Transformer: prefer existing main-run embeddings (same seed/split) for continuity
    # with the rest of the manuscript; optionally retrain if missing.
    tf_emb = OUT / "embeddings.npz"
    if not tf_emb.exists():
        _train_one("transformer", bundle, cfg)
        tf_emb = COMPARE / "transformer" / "embeddings.npz"

    data = load_table()
    X_vals = bundle["X"][..., : cfg.n_value_channels]

    rows = []
    # Main Transformer table (single-seed z; ensemble robustness if available)
    unc_dir = OUT / "uncertainty"
    if (unc_dir / "ensemble_states.npz").exists():
        M_tf = np.load(unc_dir / "ensemble_states.npz")["m_bar"]
        print("Transformer table: ensemble mean states")
        rows.append(
            evaluate_table(
                "transformer",
                M_tf,
                data,
                unc_path=unc_dir / "uncertainty_table.csv",
            )
        )
    else:
        M_tf = np.load(tf_emb)["z"]
        rows.append(evaluate_table("transformer", M_tf, data, robustness_default=0.70))

    for et in ("lstm", "linear"):
        z = np.load(COMPARE / et / "embeddings.npz")["z"]
        # No multi-seed ensemble yet for alternatives: score geometry with neutral robustness
        # and also report Q5 = mean of the other five properties in the paper table.
        rows.append(evaluate_table(et, z, data, robustness_default=0.65))

    rows.append(evaluate_table("classical", classical_summaries(X_vals), data, robustness_default=0.55))
    rows.append(evaluate_table("pca_lagged", pca_lagged(X_vals, d=32)[0], data, robustness_default=0.60))

    df = pd.DataFrame(rows)
    prop_keys = [
        "S_structure",
        "S_personalization",
        "S_persistence",
        "S_interpretability",
        "S_robustness",
        "S_reusability",
    ]
    df["Q5"] = df[
        [k for k in prop_keys if k != "S_robustness"]
    ].mean(axis=1)

    keep = ["table", "Q", "Q5", *prop_keys, "structure_acc", "reuse_gain"]
    out = df[[c for c in keep if c in df.columns]].copy()
    out_path = COMPARE / "encoder_compare_Q.csv"
    out.to_csv(out_path, index=False)
    (COMPARE / "encoder_compare_Q.json").write_text(
        out.to_json(orient="records", indent=2), encoding="utf-8"
    )
    print(out.to_string(index=False))
    print("wrote", out_path)

    # Accuracies from split_info
    acc_rows = []
    if (OUT / "split_info.json").exists():
        si = json.loads((OUT / "split_info.json").read_text())
        acc_rows.append({"encoder": "transformer", "heldout_acc": si.get("best_test_accuracy")})
    for et in ("lstm", "linear"):
        si_path = COMPARE / et / "split_info.json"
        if si_path.exists():
            si = json.loads(si_path.read_text())
            acc_rows.append({"encoder": et, "heldout_acc": si.get("best_test_accuracy")})
    pd.DataFrame(acc_rows).to_csv(COMPARE / "encoder_compare_acc.csv", index=False)

    mpl.rcParams.update({"font.family": "serif", "savefig.bbox": "tight", "figure.dpi": 140})
    labels = ["Structure", "Personalization", "Persistence", "Interpretability", "Robustness", "Reusability"]
    focus = out[out["table"].isin(["transformer", "lstm", "linear", "classical", "pca_lagged"])]
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    x = np.arange(len(prop_keys))
    width = 0.15
    colors = {
        "transformer": "#0b6e4f",
        "lstm": "#1d4e89",
        "linear": "#6b21a8",
        "classical": "#b45309",
        "pca_lagged": "#64748b",
    }
    for i, (_, row) in enumerate(focus.iterrows()):
        vals = [row[p] for p in prop_keys]
        ax.bar(
            x + (i - 2) * width,
            vals,
            width=width,
            label=f"{row['table']} (Q={row['Q']:.2f})",
            color=colors.get(row["table"], "0.4"),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Property score $S_j\in[0,1]$")
    ax.set_title("Encoder comparison on the SoccerMon $P$/$Q$ ladder")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_encoder_compare_Q.{ext}", facecolor="white")
    plt.close(fig)
    print("wrote fig_encoder_compare_Q")


if __name__ == "__main__":
    main()
