# Pseudocode — paper 1 simulation DGP

```
Input: N, T, p, q0, W0, scenario ∈ {A,C,D,F}, σ_τ, regime_mode, seed
Output: X[i,t,j], mask[i,t,j], m0[i,t,k], regime[i,t]

1. Assign each subject to a Team×Season-like regime r ∈ {0,1,2,3}.
2. Draw subject effects a[i,j] ~ N(0, σ_a²).
3. If personalization: u[i] ~ N(0, σ_τ²); τ[i] ← τ0 * exp(u[i]).
   Else τ[i] ← τ0.
4. For each subject i, day t = 1..T, channel j = 1..p:
     μ ← regime_mean[j, r(i,t)]
     If regime_mode = physiology+exposure: adjust τ or weights by r.
     x[i,t,j] ← μ + a[i,j] + φ[j] * x[i,t-1,j] + ε,  ε ~ N(0, σ_ε²)
5. Build lag weights w[k,j,ℓ; τ[i]] by scenario:
     A: w(ℓ) ∝ exp(-ℓ/τ)
     C: w(ℓ) ∝ Gamma(ℓ+1; shape, scale)  # peak away from 0
     D: w ← α * exp(-ℓ/τ_fast) + (1-α) * Gamma(...)
     F: m0 ← N(0,I) independent of X   # or m0 ← one-hot(regime) only
6. For each i,t,k:
     m0[i,t,k] ← Σ_j Σ_{ℓ=0}^{W0-1} w[k,j,ℓ;i] * x[i, t-ℓ, j]   (0 if t-ℓ < 1)
7. Apply missingness (optional): MCAR / MAR / protocol.
8. Build windows of length W ending at times t ∈ {W, W+stride, ...}.
9. Split subjects into train/test.
10. Fit estimator M̂ on train windows (regime probe or reconstruction).
11. Extract m̂ on test; align to m0 via orthogonal Procrustes (within replicate).
12. Record metrics; repeat for Monte Carlo replicates.
```

Training criterion for learned encoders in the paper 1 simulation study: regime classification probe (mirrors real-data estimator) **and/or** supervised regression onto oracle \(m^0\) as an optimistic reference. Primary reported path = regime probe (honest match to SoccerMon). Optional oracle-supervised encoder = upper bound on encoder capacity.
