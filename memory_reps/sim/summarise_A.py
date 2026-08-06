#!/usr/bin/env python3
"""Summarise Scenario A finished replicates (aggregation only)."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG = Path(__file__).resolve().parents[2]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from memory_reps.sim.common.summarise import main_for

if __name__ == "__main__":
    main_for("scenario_A")
