#!/usr/bin/env python3
"""Nuclear simulation pilot for Paper 1 memory-operator recovery.

DEPRECATED for long Monte Carlo runs.
Prefer the restartable per-scenario drivers in
  memory_reps/sim/scenario_A|B|C|D/
See memory_reps/sim/README_ROBUST.md

This module remains for quick monolithic pilots only.

Usage:
  caffeinate -dims memory_reps/.venv/bin/python -m memory_reps.sim.run_nuclear --pilot
  caffeinate -dims memory_reps/.venv/bin/python -m memory_reps.sim.run_nuclear --mc 20
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .dgp import DGPConfig, generate_panel, make_windows, subject_split
from .estimators import fit_all_estimators
from .metrics import evaluate_representation

OUT = Path(__file__).resolve().parents[1] / "outputs" / "sim_nuclear"


def run_one(
    scenario: str,
    W0: int,
    W: int,
    sigma_tau: float,
    regime_mode: str,
    seed: int,
    n_subjects: int,
    n_days: int,
    epochs: int,
    device: str,
    estimators: list[str] | None = None,
) -> list[dict]:
    cfg = DGPConfig(
        n_subjects=n_subjects,
        n_days=n_days,
        scenario=scenario,
        W0=W0,
        sigma_tau=sigma_tau,
        regime_mode=regime_mode,
        seed=seed,
        tau0=4.0 if scenario == "A" else 6.0,
    )
    panel = generate_panel(cfg)
    win = make_windows(panel, W=W, stride=7, include_masks=True)
    train, test = subject_split(win["subject"], test_frac=0.25, seed=seed)
    states = fit_all_estimators(
        win["X"],
        win["y_regime"],
        win["m0"],
        train,
        win["n_value_channels"],
        d=8,
        epochs=epochs,
        device=device,
    )
    if estimators is not None:
        states = {k: v for k, v in states.items() if k in estimators}

    rows = []
    for name, M in states.items():
        met = evaluate_representation(
            M,
            win["m0"],
            win["subject"],
            win["t_end"],
            win["y_regime"],
            train,
            test,
        )
        met.update(
            {
                "estimator": name,
                "scenario": scenario,
                "W0": W0,
                "W": W,
                "sigma_tau": sigma_tau,
                "regime_mode": regime_mode,
                "seed": seed,
                "n_windows": int(len(M)),
                "n_train": int(train.sum()),
                "n_test": int(test.sum()),
            }
        )
        rows.append(met)
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "procrustes_corr",
        "mean_cca",
        "dist_corr",
        "regime_acc",
        "wb_ratio",
        "within_cos",
        "between_cos",
        "down_r2",
        "down_acc",
        "rho_lag1",
    ]
    keys = ["sim_block", "scenario", "W0", "W", "sigma_tau", "regime_mode", "estimator"]
    rows = []
    for key, g in df.groupby(keys, dropna=False):
        rec = dict(zip(keys, key))
        rec["n_mc"] = len(g)
        for m in metrics:
            if m not in g:
                continue
            vals = g[m].astype(float)
            rec[f"{m}_mean"] = float(vals.mean())
            rec[f"{m}_se"] = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="Small N/T and few MC")
    ap.add_argument("--mc", type=int, default=None, help="Monte Carlo replicates")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    if args.pilot:
        n_subjects, n_days, mc, epochs = 40, 90, 3, 8
    else:
        n_subjects, n_days, mc, epochs = 60, 120, 10, 15
    if args.mc is not None:
        mc = args.mc
    if args.epochs is not None:
        epochs = args.epochs

    args.out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    t0 = time.time()

    # --- Sim I: recovery by memory shape ---
    for scenario in ["A", "C", "D"]:
        for seed in range(mc):
            print(f"[I] scenario={scenario} seed={seed}", flush=True)
            rows = run_one(
                scenario=scenario,
                W0=28,
                W=28,
                sigma_tau=0.0,
                regime_mode="exposure",
                seed=1000 + seed,
                n_subjects=n_subjects,
                n_days=n_days,
                epochs=epochs,
                device=args.device,
            )
            for r in rows:
                r["sim_block"] = "I_recovery"
            all_rows.extend(rows)

    # --- Sim II: personalization ---
    for sigma_tau in [0.0, 0.25, 0.75]:
        for regime_mode in ["exposure", "physiology"]:
            for seed in range(mc):
                print(f"[II] sigma_tau={sigma_tau} mode={regime_mode} seed={seed}", flush=True)
                rows = run_one(
                    scenario="A",
                    W0=28,
                    W=28,
                    sigma_tau=sigma_tau,
                    regime_mode=regime_mode,
                    seed=2000 + seed + int(10 * sigma_tau) + (0 if regime_mode == "exposure" else 50),
                    n_subjects=n_subjects,
                    n_days=n_days,
                    epochs=epochs,
                    device=args.device,
                )
                for r in rows:
                    r["sim_block"] = "II_personalization"
                all_rows.extend(rows)

    # --- Sim IV: window misspecification ---
    for W0 in [14, 28]:
        for W in [7, 14, 28, 42]:
            for seed in range(mc):
                print(f"[IV] W0={W0} W={W} seed={seed}", flush=True)
                rows = run_one(
                    scenario="A",
                    W0=W0,
                    W=W,
                    sigma_tau=0.0,
                    regime_mode="exposure",
                    seed=3000 + 100 * W0 + W + seed,
                    n_subjects=n_subjects,
                    n_days=max(n_days, W + 40),
                    epochs=epochs,
                    device=args.device,
                )
                for r in rows:
                    r["sim_block"] = "IV_window"
                all_rows.extend(rows)

    # --- Negative control ---
    for seed in range(mc):
        print(f"[V] negative control seed={seed}", flush=True)
        rows = run_one(
            scenario="F",
            W0=28,
            W=28,
            sigma_tau=0.0,
            regime_mode="exposure",
            seed=4000 + seed,
            n_subjects=n_subjects,
            n_days=n_days,
            epochs=epochs,
            device=args.device,
        )
        for r in rows:
            r["sim_block"] = "V_negative"
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    raw_path = args.out / "nuclear_raw.csv"
    df.to_csv(raw_path, index=False)
    summ = summarize(df)
    summ_path = args.out / "nuclear_summary.csv"
    summ.to_csv(summ_path, index=False)

    meta = {
        "n_subjects": n_subjects,
        "n_days": n_days,
        "mc": mc,
        "epochs": epochs,
        "device": args.device,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_rows": len(df),
        "note": "Pilot/MC results only — do not invent numbers beyond these files.",
    }
    (args.out / "nuclear_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(f"Wrote {raw_path}")
    print(f"Wrote {summ_path}")


if __name__ == "__main__":
    main()
