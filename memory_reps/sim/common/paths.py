"""Filesystem roots for the robust simulation layout."""

from __future__ import annotations

from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = SIM_ROOT / "outputs"
LOG_DIR = SIM_ROOT / "logs"
