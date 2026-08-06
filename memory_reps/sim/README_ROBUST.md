# Robust CSDA simulation framework

**Optimise for robustness rather than speed.** A simulation that can safely run for 48 hours inside a detached `screen` session and resume after interruption is preferred over a faster but monolithic implementation.

This layout replaces the all-in-one `run_nuclear.py` pilot driver for production Monte Carlo. It does **not** launch a huge full factorial. Each scientific block is an independent scenario.

## Layout

```text
sim/
  common/           # I/O, resume, scoring, runner
  scenario_A/       # I  — basic recovery (shapes A/C/D)
  scenario_B/       # II — personalization × regime
  scenario_C/       # IV — window misspecification
  scenario_D/       # V  — negative control
  outputs/
    scenario_A/<cell_id>/rep_001.csv
    ...
  logs/
    scenario_A.log
  summarise_A.py … summarise_D.py
```

## Principles

1. Scenarios are independent — never one master that launches A–D together.
2. Monte Carlo replicates are independent; `seed = base_seed + replicate`.
3. Every finished replicate is written to disk immediately (`rep_XXX.csv`).
4. If `rep_057.csv` exists, it is skipped on restart.
5. A crashed replicate writes `rep_XXX.error.txt` and the scenario continues.
6. Summaries only aggregate finished CSVs — they never rerun fits.
7. No figures during simulation; CSV/Parquet only.
8. Parallelise only over replicates; `n_jobs = min(cores-1, 4)` unless overridden.
9. Torch models are deleted after state extraction (`gc` / `empty_cache`).

## Metric columns (per row)

`Scenario, Replicate, Method, Window, Dimension, Recoverability, Personalization, Persistence, Interpretability, Stability, Reusability, Q, Runtime`

(`Stability` is NaN within a single replicate; fill later from multi-config analyses.)

## Execution (one scenario at a time)

From the repo root (`SoccerMon/`):

```bash
# Smoke test (tiny)
python memory_reps/sim/scenario_A/run_scenario_A.py --pilot --n-jobs 1

# Production-style (example: 100 MC, CPU, capped workers)
screen -S simA
caffeinate -dims python memory_reps/sim/scenario_A/run_scenario_A.py --mc 100 --n-jobs 2 --device cpu
# Ctrl-A D to detach

# Later / other machine / after crash — same command resumes
python memory_reps/sim/scenario_A/run_scenario_A.py --mc 100 --n-jobs 2
```

Other scenarios:

```bash
python memory_reps/sim/scenario_B/run_scenario_B.py --mc 100
python memory_reps/sim/scenario_C/run_scenario_C.py --mc 100
python memory_reps/sim/scenario_D/run_scenario_D.py --mc 100
```

## Aggregation (no simulation)

```bash
python memory_reps/sim/summarise_A.py
python memory_reps/sim/summarise_B.py
python memory_reps/sim/summarise_C.py
python memory_reps/sim/summarise_D.py
```

Writes `sim/outputs/scenario_X/all_replicates.csv` and `summary.csv`.

## Mapping to the nuclear protocol

| Scenario | Nuclear block | Cells |
|----------|---------------|-------|
| A | I recovery | shape_A_exp, shape_C_gamma, shape_D_biphasic |
| B | II personalization | σ_τ × {exposure, physiology} |
| C | IV window | W0 ∈ {14,28} × W ∈ {7,14,28,42} |
| D | V negative | no_memory_F |

The legacy `run_nuclear.py` pilot remains for quick checks; prefer this framework for camera-ready Monte Carlo.
