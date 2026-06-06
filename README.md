# Stochastic Interest Rate Modelling: CIR & Two-Factor CIR

**Finance Club IIT Roorkee — Open Projects 2026**

A complete implementation of the **Cox-Ingersoll-Ross (CIR)** short-rate model and its **Two-Factor extension (Longstaff-Schwartz)**, calibrated on real US zero-coupon yield curve data.

---

## Results at a Glance

| Model | Out-of-Sample R² | RMSE | Target |
|-------|-----------------|------|--------|
| Base CIR | **0.9237** | 19.7 bps | ≥ 0.85 ✓ |
| Two-Factor CIR | **0.9394** | 17.5 bps | ≥ 0.85 ✓ |

*Prediction task: reconstruct the 6M–2Y yield curve from the 3M rate alone.*

---

## Repository Structure

```
.
├── CIR_Interest_Rate_Modelling.ipynb   # Main notebook (complete project)
├── train_data.csv                       # Training: daily yields 2016–2024 (9 maturities)
├── test_data.csv                        # Test: daily yields 2024–2026 (5 maturities)
├── test_data_3M.csv                     # Test input: 3M rate only (model observable)
├── requirements.txt                     # Python dependencies
└── README.md                            # This file
```

---

## Project Overview

### The Problem

Given a time series of **zero-coupon bond yields** across 9 maturities (3M to 30Y), the goal is to:

1. **Calibrate** a stochastic short-rate model (CIR) on training data
2. **Reconstruct the full yield curve** at test time using *only* the 3-Month rate as input
3. Achieve out-of-sample R² > 0.85 on the held-out 6M, 9M, 1Y, and 2Y yields

### The Models

**Base CIR (Cox-Ingersoll-Ross, 1985)**  
The instantaneous short rate follows:

$$dr_t = \kappa(\theta - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

with closed-form bond pricing via affine term structure:

$$y(\tau) = \frac{B(\tau)\,r_t - \ln A(\tau)}{\tau}$$

Three parameters: κ (mean-reversion speed), θ (long-run mean), σ (volatility).

**Two-Factor CIR (Longstaff-Schwartz, 1992)**  
The short rate is the sum of two independent CIR processes:

$$r_t = x_t + y_t, \quad x_t \sim \text{CIR}(\kappa_x, \theta_x, \sigma_x), \quad y_t \sim \text{CIR}(\kappa_y, \theta_y, \sigma_y)$$

Bond prices factorise: P(t,T) = Pₓ · Pᵧ → yields add additively. Seven parameters total.

---

## Calibration Strategy

- **Objective**: Global cross-sectional least squares over all training dates and all 9 maturities
- **Optimiser**: L-BFGS-B in log/logit parameter space (enforces positivity without constraints)
- **Warm start**: OLS-based initial estimates from the discretised AR(1) form of the CIR SDE
- **Factor decomposition** (Two-Factor): x = α·r₀, y = (1-α)·r₀, with α calibrated jointly

---

## Calibrated Parameters

**Base CIR:**
- κ = 0.16598 (shock half-life ≈ 4.2 years)
- θ = 2.44% (long-run equilibrium rate)
- σ = 0.002443

**Two-Factor CIR:**
- α = 0.2166 (split ratio)
- Factor X (level): κₓ = 0.00002, θₓ ≈ 788%, σₓ = 0.001765
- Factor Y (slope): κᵧ = 0.3001, θᵧ = 1.78%, σᵧ = 0.007509

---

## Key Findings

1. **Base CIR achieves R² = 0.924** — exceeds the 0.85 threshold from just 3 parameters.
2. **Two-Factor CIR improves to R² = 0.939** (+1.6 pp), with the largest gains at medium maturities (9M–1Y).
3. **PCA analysis** shows 2 factors explain 99.3% of yield curve variation, validating the two-factor model choice.
4. **The 2Y maturity is hardest** (base R² ≈ 0.39, 2F R² ≈ 0.51) — it encodes forward rate expectations not present in the instantaneous 3M rate.
5. **Regime shift** (yield curve inversion 2022–2024 in the test period) is the primary source of OOS degradation.

---

## Setup & Running

### Requirements

```bash
pip install -r requirements.txt
```

### Run the Notebook

```bash
jupyter notebook CIR_Interest_Rate_Modelling.ipynb
```

Or open on **Google Colab**: upload the files and update the three path variables in Cell 2 to point to your Drive location.

### Data Files

The CSV files must be in the same directory as the notebook (or update the path variables in Cell 2).

---

## Dependencies

- Python ≥ 3.8
- numpy, pandas, scipy, matplotlib, seaborn, scikit-learn

See `requirements.txt` for exact versions.

---

## References

1. Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985). *A Theory of the Term Structure of Interest Rates*. Econometrica, 53(2), 385–407.
2. Longstaff, F. A., & Schwartz, E. S. (1992). *Interest Rate Volatility and the Term Structure: A Two-Factor General Equilibrium Model*. Journal of Finance, 47(4), 1259–1282.
3. Brigo, D., & Mercurio, F. (2006). *Interest Rate Models — Theory and Practice* (2nd ed.). Springer Finance.
