"""Immediate per-replicate I/O with resume skips."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import OUTPUT_DIR
from .scoring import METRIC_COLUMNS


def cell_dir(scenario: str, cell_id: str) -> Path:
    return OUTPUT_DIR / scenario / cell_id


def rep_path(scenario: str, cell_id: str, replicate: int) -> Path:
    return cell_dir(scenario, cell_id) / f"rep_{replicate:03d}.csv"


def list_finished_reps(scenario: str, cell_id: str) -> set[int]:
    d = cell_dir(scenario, cell_id)
    if not d.exists():
        return set()
    done: set[int] = set()
    for p in d.glob("rep_*.csv"):
        try:
            done.add(int(p.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return done


def write_rep_csv(path: Path, rows: list[dict]) -> None:
    """Atomic-ish write: temp then replace. Never buffers until scenario end."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in METRIC_COLUMNS:
        if col not in df.columns:
            df[col] = float("nan")
    # Keep required columns first; allow extras (seed, W0, …) after.
    ordered = [c for c in METRIC_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    df = df[ordered + extras]
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def load_finished_frame(scenario: str) -> pd.DataFrame:
    root = OUTPUT_DIR / scenario
    if not root.exists():
        return pd.DataFrame(columns=METRIC_COLUMNS)
    frames = []
    for p in sorted(root.glob("**/rep_*.csv")):
        try:
            frames.append(pd.read_csv(p))
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=METRIC_COLUMNS)
    return pd.concat(frames, ignore_index=True)
