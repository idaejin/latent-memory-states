"""Scenario C — window misspecification (nuclear block IV)."""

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


SCENARIO = "scenario_C"
BASE_SEED = 30_000


def cells() -> list[CellSpec]:
    out = []
    for W0 in (14, 28):
        for W in (7, 14, 28, 42):
            out.append(
                CellSpec(
                    cell_id=f"W0_{W0}_W_{W}",
                    dgp_scenario="A",
                    W0=W0,
                    W=W,
                )
            )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = ap.parse_args(argv)
    kw = settings_from_args(args)
    cfg = RunConfig(
        scenario_name=SCENARIO,
        cells=cells(),
        base_seed=args.base_seed or BASE_SEED,
        **kw,
        extra_log={"block": "IV_window"},
    )
    run_scenario(cfg)


if __name__ == "__main__":
    main()
