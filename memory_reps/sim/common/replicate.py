"""Single Monte Carlo replicate: DGP → estimators → property rows → disk."""

from __future__ import annotations

import gc
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np

from memory_reps.sim.dgp import DGPConfig, generate_panel, make_windows, subject_split
from memory_reps.sim.estimators import DEFAULT_ESTIMATORS, fit_all_estimators
from memory_reps.sim.metrics import evaluate_representation

from .io import rep_path, write_rep_csv
from .scoring import metrics_from_evaluation


@dataclass(frozen=True)
class CellSpec:
    """One independent parameter cell inside a scenario."""

    cell_id: str
    dgp_scenario: str  # A, C, D, F
    W0: int
    W: int
    sigma_tau: float = 0.0
    regime_mode: str = "exposure"
    extra: dict[str, Any] | None = None


def run_one_replicate(
    *,
    scenario_name: str,
    cell: CellSpec,
    replicate: int,
    base_seed: int,
    n_subjects: int,
    n_days: int,
    epochs: int,
    dimension: int,
    device: str,
    estimators: list[str] | None,
    stride: int = 7,
) -> dict:
    """
    Execute one replicate for one cell.
    Writes CSV immediately on success; returns status dict for logging.
    Never raises to the caller for model failures — returns error status.
    """
    seed = int(base_seed + replicate)
    out_path = rep_path(scenario_name, cell.cell_id, replicate)
    if out_path.exists():
        return {
            "status": "skipped",
            "replicate": replicate,
            "seed": seed,
            "cell_id": cell.cell_id,
            "path": str(out_path),
        }

    t0 = time.time()
    try:
        cfg = DGPConfig(
            n_subjects=n_subjects,
            n_days=max(n_days, cell.W + 40),
            scenario=cell.dgp_scenario,
            W0=cell.W0,
            sigma_tau=cell.sigma_tau,
            regime_mode=cell.regime_mode,
            seed=seed,
            tau0=4.0 if cell.dgp_scenario == "A" else 6.0,
        )
        panel = generate_panel(cfg)
        win = make_windows(panel, W=cell.W, stride=stride, include_masks=True)
        train, test = subject_split(win["subject"], test_frac=0.25, seed=seed)
        methods = list(estimators) if estimators is not None else list(DEFAULT_ESTIMATORS)
        states = fit_all_estimators(
            win["X"],
            win["y_regime"],
            win["m0"],
            train,
            win["n_value_channels"],
            d=dimension,
            epochs=epochs,
            device=device,
            estimators=methods,
        )

        rows = []
        for name, M in states.items():
            raw = evaluate_representation(
                M,
                win["m0"],
                win["subject"],
                win["t_end"],
                win["y_regime"],
                train,
                test,
            )
            props = metrics_from_evaluation(raw)
            elapsed = time.time() - t0
            row = {
                "Scenario": scenario_name,
                "Replicate": replicate,
                "Method": name,
                "Window": cell.W,
                "Dimension": dimension,
                **props,
                "Runtime": round(elapsed, 3),
                "seed": seed,
                "cell_id": cell.cell_id,
                "dgp_scenario": cell.dgp_scenario,
                "W0": cell.W0,
                "sigma_tau": cell.sigma_tau,
                "regime_mode": cell.regime_mode,
                "procrustes_corr": raw.get("procrustes_corr"),
                "regime_acc": raw.get("regime_acc"),
                "wb_ratio": raw.get("wb_ratio"),
            }
            if cell.extra:
                row.update(cell.extra)
            rows.append(row)

        write_rep_csv(out_path, rows)
        del states, panel, win
        gc.collect()
        return {
            "status": "ok",
            "replicate": replicate,
            "seed": seed,
            "cell_id": cell.cell_id,
            "elapsed": round(time.time() - t0, 3),
            "n_methods": len(rows),
            "path": str(out_path),
            "Q_mean": float(np.nanmean([r["Q"] for r in rows])),
        }
    except Exception as exc:  # noqa: BLE001 — must not kill the scenario
        err_path = out_path.with_suffix(".error.txt")
        err_path.parent.mkdir(parents=True, exist_ok=True)
        err_path.write_text(
            f"replicate={replicate}\nseed={seed}\ncell={cell.cell_id}\n"
            f"{exc!r}\n\n{traceback.format_exc()}"
        )
        return {
            "status": "error",
            "replicate": replicate,
            "seed": seed,
            "cell_id": cell.cell_id,
            "elapsed": round(time.time() - t0, 3),
            "error": repr(exc),
            "error_path": str(err_path),
        }
