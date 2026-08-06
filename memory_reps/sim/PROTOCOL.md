# Simulation protocol — Paper 1 (nuclear first)

Do **not** invent results. Distinguishes: implemented code, pilot runs, full MC.

## Scientific purpose

Determine whether a learned memory representation recovers known properties of a data-generating memory process — **not** whether a Transformer predicts well.

## Nuclear package (priority)

| ID | Name | Question |
|----|------|----------|
| **I** | Basic recovery | Can \(\widehat m\) recover geometry of \(m^0\) under short / delayed / biphasic memory? |
| **II** | Personalization vs regime | Do personalization metrics track \(\sigma_\tau^2\) and survive exposure-only regimes? |
| **IV** | Window misspecification | How does recovery depend on fitted \(W\) vs true \(W_0\)? |
| **V** | Negative control | Does the evidence ladder falsely succeed under noise / regime-only data? |

Deferred: full Sim III (missingness factorial), Sim V full factorial SNR×N, TCN, FPCA, 100 MC unless runtime allows.

## Core DGP (summary)

1. Generate \(p\) exposure channels with regime means, subject effects, AR(1), noise.  
2. Form true latent state \(m^0_i(t)\in\mathbb{R}^{q_0}\) via lag weights \(w_{kj}(\ell;\psi_i)\).  
3. Optionally apply missingness; build windows of length \(W\).  
4. Fit estimators; evaluate with rotation-invariant metrics vs oracle \(m^0\).

### Lag-weight scenarios (nuclear)

- **A** Short exponential \(\tau\) small  
- **C** Delayed / gamma-peaked  
- **D** Biphasic (immediate + delayed)  
- **F** Negative control: \(m^0\) = noise (or regime indicator only)

### Personalization (Sim II)

\(\log\tau_i=\log\tau_0+u_i\), \(u_i\sim N(0,\sigma_\tau^2)\), \(\sigma_\tau\in\{0,0.25,0.75\}\).

### Regime mechanisms (Sim II)

1. Exposure-only: regime shifts \(\mu_{jr}\) only.  
2. Exposure+physiology: also shift \(\tau\) or weight shape by regime.

## Estimators (nuclear pilot)

1. Oracle \(m^0\) (upper bound)  
2. Learned Transformer (small)  
3. Linear window encoder  
4. Classical: ATL/CTL/ACWR + rolling means (concatenated)  
5. PCA of lagged design matrix  

(LSTM/GRU, TCN, FPCA: optional later.)

## Metrics (rotation-aware)

- Orthogonal Procrustes correlation after alignment  
- Mean canonical correlation / principal angles  
- Pairwise cosine/distance Mantel correlation  
- Within/between player similarity ratio  
- Persistence \(\rho_m(h)\) vs true  
- Regime probe accuracy (for ladder comparison)  
- Downstream frozen-probe \(R^2\) / AUC for two outcomes from different components of \(m^0\) (optional in pilot)

## Entry points

- **Production / CSDA Monte Carlo (preferred):** restartable independent drivers —
  `scenario_A` … `scenario_D` under `memory_reps/sim/` with per-replicate CSV
  checkpoints. See `README_ROBUST.md`. Optimise for robustness (48h `screen`,
  resume) rather than speed; do not launch a master full-factorial script.
- **Legacy pilot:** `memory_reps/sim/run_nuclear.py` (monolithic; OK for tiny checks).

## Pilot settings (computational)

- \(N=60\), \(T=120\) days, \(p=4\), \(q_0=3\), \(d=8\)  
- MC replicates: 5 (pilot) → scale to 50–100 for camera-ready via scenario drivers  
- Epochs: 15; CPU OK  
- Entry: `memory_reps/sim/scenario_*/run_scenario_*.py` (or legacy `run_nuclear.py`)

## Reporting rules

- Monte Carlo mean ± MC-SE; show distributions when possible.  
- Never report only the best seed/config.  
- Negative control must appear in main text or appendix.  
- Figures: lag weights (S1); recovery vs SNR; recovery vs \(W\); personalization calibration; negative-control ladder.

## Pseudocode

See `memory_reps/sim/PSEUDOCODE.md` and `dgp.py`.
