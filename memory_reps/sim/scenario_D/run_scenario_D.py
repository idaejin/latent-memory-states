"""Scenario D — negative control / no stable memory (nuclear block V)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SIM = Path(__file__).resolve().parents[1]
_PKG = _SIM.parent.parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from memory_reps.sim.common.replicate import CellSpec
from memory_reps.sim.common.runner import RunConfig, add_common_args, run_scenario, settings_from_args


SCENARIO = "scenario_D"
BASE_SEED = 40_000


def cells() -> list[CellSpec]:
    return [
        CellSpec(cell_id="no_memory_F", dgp_scenario="F", W0=28, W=28),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args(argv)
    kw = settings_from_args(args)
    cfg = RunConfig(
        scenario_name=SCENARIO,
        cells=cells(),
        base_seed=args.base_seed or BASE_SEED,
        **kw,
        extra_log={"block": "V_negative", "question": "ladder must not fake recovery"},
    )
    run_scenario(cfg)


if __name__ == "__main__":
    main()
