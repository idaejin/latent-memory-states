#!/usr/bin/env python3
"""CLI for the SoccerMon memory representation PoC."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# allow `python memory_reps/run_poc.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.config import PoCConfig
from memory_reps.windows import build_windows, load_windows, save_windows, windows_summary
# diagnostics imported lazily after training (matplotlib optional)


def _train(bundle: dict, cfg: PoCConfig) -> dict:
    try:
        import torch  # noqa: F401
        from memory_reps.train import train_encoder

        print("Backend: PyTorch Transformer")
        return train_encoder(bundle, cfg)
    except ImportError:
        from memory_reps.train_sklearn import train_encoder_sklearn

        print("Backend: sklearn PCA+MLP fallback (install torch for Transformer)")
        return train_encoder_sklearn(bundle, cfg)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SoccerMon memory representation PoC")
    p.add_argument("--db", type=Path, default=None, help="Path to soccermon.sqlite")
    p.add_argument("--out", type=Path, default=None, help="Output directory")
    p.add_argument("--window-days", type=int, default=28)
    p.add_argument("--stride-days", type=int, default=7)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embed-dim", type=int, default=32)
    p.add_argument("--max-windows", type=int, default=None, help="Smoke-test cap")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--skip-train", action="store_true", help="Only build windows / diagnostics from saved artifacts")
    p.add_argument("--windows-only", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PoCConfig()
    if args.db:
        cfg.db_path = args.db
    if args.out:
        cfg.out_dir = args.out
    cfg.window_days = args.window_days
    cfg.stride_days = args.stride_days
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.embed_dim = args.embed_dim
    cfg.max_windows = args.max_windows
    cfg.device = args.device
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    windows_path = cfg.out_dir / "windows.npz"
    if windows_path.exists() and args.skip_train:
        print(f"Loading windows from {cfg.out_dir}")
        bundle = load_windows(cfg.out_dir)
    else:
        print(f"Building {cfg.window_days}-day windows from {cfg.db_path}")
        bundle = build_windows(cfg)
        save_windows(bundle, cfg.out_dir)
        summary = windows_summary(bundle)
        summary.to_csv(cfg.out_dir / "windows_summary.csv", index=False)
        print(summary.to_string(index=False))
        print(f"Saved {bundle['X'].shape[0]} windows → {cfg.out_dir}")

    if args.windows_only:
        return

    from memory_reps.diagnostics import run_diagnostics

    if args.skip_train and (cfg.out_dir / "embeddings.npz").exists():
        import numpy as np

        emb = np.load(cfg.out_dir / "embeddings.npz")["z"]
        print("Running diagnostics on existing embeddings")
        report = run_diagnostics(bundle, emb, cfg.out_dir)
    else:
        print("Training Team×Season supervised encoder")
        result = _train(bundle, cfg)
        print(json.dumps(result["split_info"], indent=2))
        report = run_diagnostics(bundle, result["embeddings"], cfg.out_dir)

    print("Diagnostics written to", cfg.out_dir / "diagnostics_report.md")
    print(json.dumps({k: report[k] for k in report if k != "top_interpret_correlations"}, indent=2))


if __name__ == "__main__":
    main()
