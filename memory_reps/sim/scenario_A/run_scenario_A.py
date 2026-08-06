"""Scenario A — basic recovery under distinct memory shapes (nuclear block I)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python path/to/run_scenario_A.py` from any cwd.
_SIM = Path(__file__).resolve().parents[1]
_PKG = _SIM.parent.parent
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))

from memory_reps.sim.common.replicate import CellSpec
from memory_reps.sim.common.runner import RunConfig, add_common_args, run_scenario, settings_from_args


SCENARIO = "scenario_A"
BASE_SEED = 10_000


def cells() -> list[CellSpec]:
    # Independent cells: short-exp / delayed-gamma / biphasic.
    return [
        CellSpec(cell_id="shape_A_exp", dgp_scenario="A", W0=28, W=28),
        CellSpec(cell_id="shape_C_gamma", dgp_scenario="C", W0=28, W=28),
        CellSpec(cell_id="shape_D_biphasic", dgp_scenario="D", W0=28, W=28),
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
        extra_log={"block": "I_recovery", "question": "recover m0 geometry under known lag shapes"},
    )
    run_scenario(cfg)


if __name__ == "__main__":
    main()
