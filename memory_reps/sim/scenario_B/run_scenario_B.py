"""Scenario B — personalization vs regime (nuclear block II)."""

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


SCENARIO = "scenario_B"
BASE_SEED = 20_000


def cells() -> list[CellSpec]:
    out = []
    for sigma in (0.0, 0.25, 0.75):
        for mode in ("exposure", "physiology"):
            cid = f"sigma{sigma:.2f}_{mode}"
            out.append(
                CellSpec(
                    cell_id=cid,
                    dgp_scenario="A",
                    W0=28,
                    W=28,
                    sigma_tau=sigma,
                    regime_mode=mode,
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
        extra_log={"block": "II_personalization"},
    )
    run_scenario(cfg)


if __name__ == "__main__":
    main()
