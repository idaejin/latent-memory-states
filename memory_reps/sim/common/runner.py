"""Restartable scenario runner: independent cells × MC replicates."""

from __future__ import annotations

import argparse
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from .io import list_finished_reps
from .paths import LOG_DIR
from .replicate import CellSpec, run_one_replicate


def default_n_jobs(override: int | None = None) -> int:
    if override is not None and override > 0:
        return int(override)
    cores = os.cpu_count() or 2
    return max(1, min(cores - 1, 4))


@dataclass
class RunConfig:
    scenario_name: str
    cells: list[CellSpec]
    n_replicates: int = 100
    base_seed: int = 10_000
    n_subjects: int = 60
    n_days: int = 120
    epochs: int = 15
    dimension: int = 8
    device: str = "cpu"
    estimators: list[str] | None = None
    n_jobs: int | None = None
    stride: int = 7
    extra_log: dict = field(default_factory=dict)


def _setup_logger(scenario_name: str) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"sim.{scenario_name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / f"{scenario_name}.log")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _work_item(payload: dict) -> dict:
    """Top-level for ProcessPoolExecutor (must be picklable)."""
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2].parent  # .../SoccerMon
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    cell = CellSpec(**payload["cell"])
    return run_one_replicate(
        scenario_name=payload["scenario_name"],
        cell=cell,
        replicate=payload["replicate"],
        base_seed=payload["base_seed"],
        n_subjects=payload["n_subjects"],
        n_days=payload["n_days"],
        epochs=payload["epochs"],
        dimension=payload["dimension"],
        device=payload["device"],
        estimators=payload["estimators"],
        stride=payload["stride"],
    )


def _pending_jobs(cfg: RunConfig) -> list[dict]:
    jobs = []
    for cell in cfg.cells:
        done = list_finished_reps(cfg.scenario_name, cell.cell_id)
        for r in range(1, cfg.n_replicates + 1):
            if r in done:
                continue
            jobs.append(
                {
                    "scenario_name": cfg.scenario_name,
                    "cell": {
                        "cell_id": cell.cell_id,
                        "dgp_scenario": cell.dgp_scenario,
                        "W0": cell.W0,
                        "W": cell.W,
                        "sigma_tau": cell.sigma_tau,
                        "regime_mode": cell.regime_mode,
                        "extra": cell.extra,
                    },
                    "replicate": r,
                    "base_seed": cfg.base_seed,
                    "n_subjects": cfg.n_subjects,
                    "n_days": cfg.n_days,
                    "epochs": cfg.epochs,
                    "dimension": cfg.dimension,
                    "device": cfg.device,
                    "estimators": cfg.estimators,
                    "stride": cfg.stride,
                }
            )
    return jobs


def run_scenario(cfg: RunConfig) -> None:
    """
    Optimise for robustness rather than speed.
    Safe for multi-day detached `screen` sessions: skip finished reps, write
    each CSV immediately, continue after per-replicate failures.
    """
    logger = _setup_logger(cfg.scenario_name)
    n_jobs = default_n_jobs(cfg.n_jobs)
    jobs = _pending_jobs(cfg)
    total_planned = cfg.n_replicates * len(cfg.cells)
    already = total_planned - len(jobs)

    logger.info(
        "START scenario=%s cells=%d n_replicates=%d already_done=%d pending=%d "
        "n_jobs=%d device=%s subjects=%d days=%d epochs=%d dim=%d",
        cfg.scenario_name,
        len(cfg.cells),
        cfg.n_replicates,
        already,
        len(jobs),
        n_jobs,
        cfg.device,
        cfg.n_subjects,
        cfg.n_days,
        cfg.epochs,
        cfg.dimension,
    )
    if cfg.extra_log:
        logger.info("extra=%s", cfg.extra_log)

    if not jobs:
        logger.info("Nothing pending — all replicates already on disk.")
        return

    t_start = time.time()
    completed = 0
    n_ok = n_err = n_skip = 0

    def _consume(result: dict) -> None:
        nonlocal completed, n_ok, n_err, n_skip
        completed += 1
        status = result.get("status")
        if status == "ok":
            n_ok += 1
        elif status == "error":
            n_err += 1
        else:
            n_skip += 1
        elapsed = time.time() - t_start
        rate = completed / max(elapsed, 1e-6)
        remaining = len(jobs) - completed
        eta = remaining / rate if rate > 0 else float("nan")
        logger.info(
            "Scenario %s | replicate %s / cell %s | %d / %d pending done | "
            "status=%s | elapsed=%.1fs | ETA=%.1fs | seed=%s | Q≈%s",
            cfg.scenario_name,
            result.get("replicate"),
            result.get("cell_id"),
            completed,
            len(jobs),
            status,
            elapsed,
            eta,
            result.get("seed"),
            result.get("Q_mean", "n/a"),
        )
        if status == "error":
            logger.info("ERROR detail: %s (%s)", result.get("error"), result.get("error_path"))

    if n_jobs == 1:
        for payload in jobs:
            _consume(_work_item(payload))
    else:
        # Parallelise only over replicates; never nest Torch/OpenMP oversubscribe.
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futs = [ex.submit(_work_item, p) for p in jobs]
            for fut in as_completed(futs):
                try:
                    _consume(fut.result())
                except Exception as exc:  # noqa: BLE001
                    logger.info("WORKER CRASH: %r — continuing", exc)
                    n_err += 1
                    completed += 1

    logger.info(
        "DONE scenario=%s ok=%d err=%d skip=%d wall=%.1fs finished_at=%s",
        cfg.scenario_name,
        n_ok,
        n_err,
        n_skip,
        time.time() - t_start,
        datetime.now().isoformat(timespec="seconds"),
    )


def add_common_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("--mc", type=int, default=100, help="Monte Carlo replicates per cell")
    ap.add_argument("--pilot", action="store_true", help="Tiny settings for smoke tests")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--subjects", type=int, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--n-jobs", type=int, default=None, help="Override; default min(cores-1,4)")
    ap.add_argument("--base-seed", type=int, default=None)
    ap.add_argument(
        "--methods",
        type=str,
        default="oracle,classical,pca_lagged,linear_sklearn,transformer,linear_torch",
        help="Comma-separated estimator names",
    )
    return ap


def settings_from_args(args: argparse.Namespace) -> dict:
    if args.pilot:
        n_subjects, n_days, epochs, mc = 20, 60, 3, min(args.mc, 2)
    else:
        n_subjects, n_days, epochs, mc = 60, 120, 15, args.mc
    if args.subjects is not None:
        n_subjects = args.subjects
    if args.days is not None:
        n_days = args.days
    if args.epochs is not None:
        epochs = args.epochs
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    return {
        "n_replicates": mc,
        "n_subjects": n_subjects,
        "n_days": n_days,
        "epochs": epochs,
        "dimension": args.dim,
        "device": args.device,
        "n_jobs": args.n_jobs,
        "estimators": methods,
    }
