#!/usr/bin/env python3
"""Run SSL memory representation training and ladder diagnostics."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_reps.config import PoCConfig
from memory_reps.train_ssl import train_ssl_encoder
from memory_reps.windows import load_windows
# diagnostics imported lazily (matplotlib can abort on this external-drive venv)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SSL memory representation PoC")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", type=str, default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PoCConfig()
    if args.out:
        cfg.out_dir = args.out
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.device = args.device

    windows_root = cfg.out_dir
    if not (windows_root / "windows.npz").exists():
        raise SystemExit(f"Missing windows at {windows_root}; run run_poc.py first.")

    bundle = load_windows(windows_root)
    print(f"Loaded {bundle['X'].shape[0]} windows; training SSL encoder")
    result = train_ssl_encoder(bundle, cfg, out_subdir="ssl")
    ssl_dir = result["out_dir"]
    print(json.dumps(result["split_info"], indent=2))

    # Copy window meta into ssl dir for probes that expect co-located files
    for name in ("windows.npz", "windows_meta.jsonl", "windows_side.json"):
        src = windows_root / name
        dst = ssl_dir / name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    report = None
    try:
        from memory_reps.diagnostics import run_diagnostics

        report = run_diagnostics(bundle, result["embeddings"], ssl_dir)
        print("Diagnostics →", ssl_dir / "diagnostics_report.md")
        print(json.dumps({k: report[k] for k in report if k != "top_interpret_correlations"}, indent=2))
    except Exception as e:
        print(f"Diagnostics skipped ({type(e).__name__}: {e})")
        (ssl_dir / "diagnostics_skipped.txt").write_text(str(e), encoding="utf-8")


if __name__ == "__main__":
    main()
