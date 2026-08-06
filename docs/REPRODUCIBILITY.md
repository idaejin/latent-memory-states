# Reproducibility

This document describes how to reproduce the **latent memory table** analyses
accompanying the manuscript *Learning Latent Memory States from Longitudinal Athlete Monitoring Data*.

## 1. Environment

- Python ≥ 3.10 with `pip`
- Optional but recommended: PyTorch (CPU is enough for the reported SoccerMon run)
- R ≥ 4.2 with packages `mgcv`, `jsonlite`
- LaTeX (`pdflatex`) to compile `paper/paper1_latent_memory_states.tex`

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# If torch is not pulled in automatically:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

R packages:

```r
install.packages(c("mgcv", "jsonlite"))
```

## 2. Data (not in git)

SoccerMon raw data are **not** shipped. Obtain the public release:

- https://doi.org/10.1038/s41597-024-03386-x
- https://doi.org/10.5281/zenodo.10033832

Build or obtain a local `soccermon.sqlite` (or equivalent) with a player-day panel
containing the channels in `memory_reps/config.py`, then:

```bash
export SOCCERMON_DB=/path/to/soccermon.sqlite
# or: ln -s /path/to/soccermon.sqlite data/soccermon.sqlite
```

Without this file, you can still run **pilot simulations** (Section 3.3).

## 3. Pipeline overview

| Stage | Command / script | Output |
|------|-------------------|--------|
| Windows + encoder | `python -m memory_reps.run_poc --db "$SOCCERMON_DB" --out memory_reps/outputs` | `windows.npz`, `embeddings.npz` |
| Table quality \(P/Q\) | `python -m memory_reps.table_quality` | `table_quality_Q.csv`, figures |
| Diagnostics / figures | `python -m memory_reps.make_main_figures` (and related `make_*`) | `paper/figures/` |
| GAMM export | `python -m memory_reps.export_gamm_data` | `gamm_mgcv_input.csv` |
| GAMM fit (R) | `Rscript R/fit_gamm_mgcv.R .` | `gamm_mgcv_*.csv`, curves |
| Uncertainty ensemble | `python -m memory_reps.uncertainty_ensemble` | `outputs/uncertainty/` |
| Pilot sims | `python memory_reps/sim/scenario_A/run_scenario_A.py --pilot` (and B–D) | `memory_reps/sim/outputs/scenario_*/summary.csv` |

Default windowing matches the manuscript: \(W=28\), stride \(=7\), \(d=32\),
player-grouped holdout, train-only channel standardization.

## 4. Minimal smoke test (no SoccerMon)

```bash
python -c "from memory_reps.sim.dgp import *; print('sim import ok')"
python memory_reps/sim/scenario_A/run_scenario_A.py --pilot --n-jobs 1
```

(Exact CLI flags may vary; see the scenario driver scripts under `memory_reps/sim/scenario_*/`.)

## 5. Manuscript figures

Figures under `paper/figures/` are regenerated from exported tables where possible.
After populating `memory_reps/outputs/`:

```bash
python -m memory_reps.make_main_figures
python -m memory_reps.make_table_validation_figs
```

Then:

```bash
cd paper
pdflatex paper1_latent_memory_states.tex
pdflatex paper1_latent_memory_states.tex
```

## 6. Design note (Python vs R)

- **Python** estimates the memory operator and exports \(\mathcal{T}\).
- **R / mgcv** analyses the exported table (GAMMs, etc.).

Downstream statistical work should not require retraining the encoder.

## 7. Seeds and hardware

Reported SoccerMon runs use seed `42` (see `PoCConfig`) on CPU unless `--device` is set.
Ensemble uncertainty uses multiple initialization seeds with fixed player split
(`memory_reps/uncertainty_ensemble.py`).
Exact wall-clock times depend on hardware; a full Transformer train on SoccerMon-scale
windows is typically minutes on a laptop CPU.

## 8. Contact

Issues and questions: open a GitHub issue on this repository, or contact the corresponding author listed in the manuscript.
