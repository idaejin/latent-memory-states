# Latent Memory States from Longitudinal Athlete Monitoring

Code and manuscript companion for:

> **Learning Latent Memory States from Longitudinal Athlete Monitoring Data**  
> Working draft targeting *Computational Statistics & Data Analysis* (CSDA).

The scientific product is a **latent memory table**
\(\mathcal{T}=\{\widehat m_i(t),\widehat\Sigma_i(t)\}\):
a validated longitudinal representation of recent multivariate history.
Sequence encoders (Transformer, LSTM, linear) are estimators of a memory operator; statistical analysis operates on the exported table.

## Repository layout

```text
latent-memory-states-repo/
  memory_reps/          # Python package: windows, encoders, Q/P validation, figures
    sim/                # Simulation DGPs and estimators
  R/                    # mgcv GAMM fits on exported tables
  paper/                # LaTeX manuscript + figures
  data/                 # placeholder only (SoccerMon not shipped)
  docs/REPRODUCIBILITY.md
  requirements.txt
```

## What is *not* in this repository

- Raw SoccerMon sensor streams, zip archives, or `soccermon.sqlite` (large; data-use restricted).
- Trained checkpoints (`.pt`), Parquet exports, and `memory_reps/outputs/` artefacts.

Obtain SoccerMon from the public release (see `data/README.md` and `docs/REPRODUCIBILITY.md`).

## Quick start

```bash
git clone https://github.com/idaejin/latent-memory-states.git
cd latent-memory-states

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Point to your local SoccerMon SQLite build
export SOCCERMON_DB=/path/to/soccermon.sqlite

# Build windows + train Transformer encoder + export embeddings
python -m memory_reps.run_poc --db "$SOCCERMON_DB" --out memory_reps/outputs

# Score the latent memory table (P / Q)
python -m memory_reps.table_quality

# Pilot Monte Carlo (no SoccerMon required)
python memory_reps/sim/scenario_A/run_scenario_A.py --mc 100
python memory_reps/sim/scenario_B/run_scenario_B.py --mc 100
python memory_reps/sim/scenario_C/run_scenario_C.py --mc 100
python memory_reps/sim/scenario_D/run_scenario_D.py --mc 100
```

R analysis (after exporting `gamm_mgcv_input.csv`):

```bash
Rscript R/fit_gamm_mgcv.R .
```

Compile the manuscript:

```bash
cd paper && pdflatex paper1_latent_memory_states.tex
```

Full step-by-step instructions: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Licence

Code is provided for research reproducibility accompanying the manuscript.
SoccerMon data remain under their original terms (Midoglu et al., 2024).
