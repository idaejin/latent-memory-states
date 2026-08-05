#!/usr/bin/env python3
"""Appendix figures: training curves + embed_dim sensitivity."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG = Path(__file__).resolve().parent / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def plot_training_curves(history_path: Path, out_name: str = "fig_p1_training_curves"):
    hist = json.loads(history_path.read_text())
    epochs = [h["epoch"] for h in hist]
    loss = [h["train_loss"] for h in hist]
    acc = [h["accuracy"] for h in hist]
    f1 = [h.get("macro_f1", np.nan) for h in hist]

    fig, ax1 = plt.subplots(figsize=(6.8, 3.6))
    ax1.plot(epochs, loss, color="#b45309", lw=2, label="Train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Train loss", color="#b45309")
    ax2 = ax1.twinx()
    ax2.plot(epochs, acc, color="#0b6e4f", lw=2, label="Test accuracy")
    ax2.plot(epochs, f1, color="#1d4e89", lw=1.5, ls="--", label="Test macro-F1")
    ax2.set_ylabel("Held-out metric")
    ax1.set_title("Training curves (regime-supervised estimator)", loc="left")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG / f"{out_name}.pdf")
    fig.savefig(FIG / f"{out_name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out_name)


def plot_dim_sensitivity(results: dict, out_name: str = "fig_p1_dim_sensitivity"):
    dims = sorted(results.keys())
    acc = [results[d]["best_test_accuracy"] for d in dims]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(dims, acc, "o-", color="#0b6e4f", lw=2, ms=7)
    ax.set_xlabel(r"Latent dimension $d$")
    ax.set_ylabel("Held-out Team×Season accuracy")
    ax.set_title("Sensitivity to latent dimension", loc="left")
    ax.set_xticks(dims)
    ax.grid(True, color="#d9d9d4", lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / f"{out_name}.pdf")
    fig.savefig(FIG / f"{out_name}.png", dpi=300)
    plt.close(fig)
    print("wrote", out_name)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "outputs"
    plot_training_curves(out / "train_history.json")
    sens_path = out / "dim_sensitivity.json"
    if sens_path.exists():
        plot_dim_sensitivity({int(k): v for k, v in json.loads(sens_path.read_text()).items()})
