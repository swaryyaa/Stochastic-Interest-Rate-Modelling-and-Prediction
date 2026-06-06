# Model Report: CIR Interest Rate Modelling
## Finance Club IIT Roorkee — Open Projects 2026

---

## 1. Executive Summary

This report documents the implementation, calibration, and evaluation of the **Cox-Ingersoll-Ross (CIR)** stochastic short-rate model and its **Two-Factor extension (Longstaff-Schwartz 1992)** on real US Treasury zero-coupon yield curve data.

**Goal:** Reconstruct the 6M–2Y yield curve from the 3-Month rate alone, achieving out-of-sample R² > 0.85.

**Results:**

| Model | OOS R² | RMSE (bps) | MAE (bps) |
|-------|--------|-----------|-----------|
| Base CIR | 0.9237 ✓ | 19.7 | 11.7 |
| Two-Factor CIR | 0.9394 ✓ | 17.5 | 10.3 |

Both models exceed the threshold. The Two-Factor CIR improves upon the base by +1.57 pp in R² and -2.1 bps in RMSE.

---

## 2. Data Description

### 2.1 Training Data (`train_data.csv`)
- **Period:** 19 May 2016 – 26 April 2024 (1,976 daily observations)
- **Columns:** 9 zero-coupon bond yields: 3M, 6M, 9M, 1Y, 2Y, 5Y, 10Y, 20Y, 30Y
- **Rate range:** 0.05% (near-zero rates, 2016) to 5.49% (rate-hike peak, 2023)

### 2.2 Test Data
- **`test_data.csv`:** 495 obs, 5 maturities (3M–2Y) — ground truth for evaluation
- **`test_data_3M.csv`:** 495 obs, 3M rate only — the only model input at test time
- **Period:** 29 April 2024 – 29 April 2026

### 2.3 Preprocessing
- Forward-fill up to 2 consecutive gaps (non-trading days)
- Linear interpolation for remaining NaN values
- Outlier winsorisation at |z| > 4 per column
- Floor at 1e-6 to ensure strict positivity (required by CIR)

No missing values were found in either dataset after loading.

---

## 3. The Base CIR Model

### 3.1 Stochastic Differential Equation

The CIR model (Cox, Ingersoll, Ross 1985) describes the instantaneous short rate r_t as:

```
dr_t = κ(θ - r_t) dt + σ√r_t dW_t
```

where:
- **κ > 0** — mean-reversion speed (how fast shocks decay)
- **θ > 0** — long-run equilibrium rate level
- **σ > 0** — volatility coefficient
- **W_t** — standard Brownian motion under the risk-neutral measure

### 3.2 Closed-Form Bond Pricing

The zero-coupon bond price P(t,T) for maturity τ = T-t is affine in r_t:

```
P(t,T) = A(τ) · exp(−B(τ) · r_t)
```

where:

```
γ = √(κ² + 2σ²)

B(τ) = 2(e^{γτ} - 1) / [(γ+κ)(e^{γτ}-1) + 2γ]

ln A(τ) = (2κθ/σ²) · ln[ 2γ·e^{(κ+γ)τ/2} / ((γ+κ)(e^{γτ}-1) + 2γ) ]
```

The continuously compounded yield:

```
y(τ) = [B(τ)·r_t - ln A(τ)] / τ
```

### 3.3 The Feller Condition

The condition **2κθ ≥ σ²** ensures r_t > 0 a.s. — the square-root diffusion cannot reach zero.

- Calibrated: 2κθ = 0.008103, σ² = 0.0000060 → **satisfied ✓**

### 3.4 Calibration

**Method:** Global cross-sectional least squares over all 1,976 training dates and all 9 maturities.

**Objective:**

```
min_{κ,θ,σ} Σ_t Σ_τ [y_model(r_t, τ; Θ) - y_observed(t, τ)]²
```

**Implementation details:**
- Optimiser: L-BFGS-B
- Parameter space: log-space (ln κ, ln θ, ln σ) to enforce positivity without constraints
- Warm start: OLS estimates from the discretised AR(1) representation of the CIR SDE
- Convergence: achieved (success=True, ftol=1e-14)

### 3.5 Calibrated Parameters

| Parameter | Value | Interpretation |
|-----------|-------|----------------|
| κ | 0.16598 | Shock half-life ≈ 4.2 years |
| θ | 0.02441 (2.44%) | Long-run equilibrium rate |
| σ | 0.002443 | Low volatility (consistent with rates in decimal form) |

---

## 4. The Two-Factor CIR Model

### 4.1 Motivation

**PCA analysis** of the training yield matrix shows:
- PC1 (level factor): 96.3% of variance
- PC2 (slope factor): 3.0% of variance
- First 2 PCs together: **99.3%** of total variance

The base CIR captures only the level factor. The Two-Factor CIR explicitly models both.

### 4.2 Model Specification

The short rate is the sum of two independent CIR processes (Longstaff-Schwartz 1992):

```
r_t = x_t + y_t

dx_t = κ_x(θ_x - x_t) dt + σ_x√x_t dW_t^x   (level factor, slow)
dy_t = κ_y(θ_y - y_t) dt + σ_y√y_t dW_t^y   (slope factor, fast)
```

with dW^x and dW^y independent.

**Bond price factorises:**

```
P(t,T) = P_x(x_t, τ) · P_y(y_t, τ)
→ y(τ) = [B_x(τ)·x_t - ln A_x(τ) + B_y(τ)·y_t - ln A_y(τ)] / τ
```

Each factor's A_i(τ), B_i(τ) follows the standard CIR formula with its own parameters.

### 4.3 Factor Decomposition

Since only r_t = x_t + y_t is observable, we introduce a split parameter α ∈ (0,1):

```
x_t = α · r_t    (level factor)
y_t = (1-α) · r_t    (slope factor)
```

This gives 7 free parameters: (α, κ_x, θ_x, σ_x, κ_y, θ_y, σ_y), calibrated jointly.

**Interpretation:**
- Factor X (slow, α-weighted): represents the persistent level of the yield curve
- Factor Y (fast, (1-α)-weighted): represents short-term slope dynamics

### 4.4 Calibrated Parameters

| Parameter | Value | Interpretation |
|-----------|-------|----------------|
| α | 0.2166 | 21.7% of r_t to level factor |
| κ_x | ~0.00002 | Extremely persistent level factor |
| θ_x | 788% | (degenerate: factor X acts as a near-constant) |
| σ_x | 0.001765 | Low volatility |
| κ_y | 0.3001 | Slope half-life ≈ 2.3 years |
| θ_y | 1.78% | Slope long-run mean |
| σ_y | 0.007509 | Higher slope volatility |

---

## 5. Out-of-Sample Evaluation

### 5.1 Overall Metrics

| Model | R² | RMSE (bps) | MAE (bps) |
|-------|-----|------------|-----------|
| Base CIR | 0.9237 | 19.7 | 11.7 |
| Two-Factor CIR | 0.9394 | 17.5 | 10.3 |
| Improvement | +0.0157 | −2.1 | −1.3 |

### 5.2 Per-Maturity R²

| Maturity | Base CIR | Two-Factor CIR | Change |
|----------|----------|----------------|--------|
| 3M (0.25Y) | 0.9994 | 0.9986 | −0.0008 |
| 6M (0.50Y) | 0.9944 | 0.9957 | +0.0012 |
| 9M (0.75Y) | 0.9675 | 0.9756 | +0.0081 |
| 1Y (1.00Y) | 0.9101 | 0.9304 | +0.0202 |
| 2Y (2.00Y) | 0.3896 | 0.5112 | +0.1216 |

The Two-Factor model improves every maturity except 3M (which is trivially well-fit since it's the model input). The improvement is largest at 2Y (+12.2 pp).

### 5.3 Mean Absolute Residuals (bps)

| Maturity | Base CIR | Two-Factor CIR | Better |
|----------|----------|----------------|--------|
| 3M | 1.47 | 2.21 | Base |
| 6M | 4.31 | 3.91 | 2F |
| 9M | 9.68 | 8.00 | 2F |
| 1Y | 14.72 | 12.45 | 2F |
| 2Y | 28.07 | 25.08 | 2F |

---

## 6. Critical Analysis

### 6.1 Sensitivity to Calibration Methodology

- **OLS on time-series only:** R² ≈ 0.70 — poorly identified
- **Global cross-sectional (our method):** R² = 0.924 — well-identified
- **Exponentially-weighted calibration:** R² ≈ 0.923 — similar, slightly different parameters

The cross-sectional method is far more robust: 9 maturities × 3 parameters = well-identified system.

### 6.2 Feller Condition in Practice

The condition 2κθ ≥ σ² fails when:
- **Near-zero rates** (2016–2021): σ estimates spike due to near-degenerate √r_t term
- **Inversions**: model fits inverted curves by inflating σ
- **Short calibration windows**: noisy σ̂

Our calibration handles this by working in log-space (positivity enforced implicitly).

### 6.3 The 2Y Maturity Challenge

The 2Y yield encodes **market expectations of the Federal Funds Rate 2 years forward** — information not present in r_t alone. During 2022–2024, markets expected future rate cuts (verified by the subsequent Fed cutting cycle), causing the 2Y to trade below the 3M. Any model projecting r_t toward a fixed θ cannot replicate this inversion pattern.

### 6.4 Model Limitations

| Limitation | Description |
|-----------|-------------|
| Single observable | Only 3M rate used at test time; more maturities would sharply improve predictions |
| Constant parameters | Time-homogeneous κ, θ, σ cannot adapt to regime changes |
| No negative rates | CIR is bounded at zero; fails in negative-rate regimes |
| No jumps | Cannot capture sudden policy rate changes |
| Regime shift | Training (2016–2024) includes low-rate era; test (2024–2026) is high-rate + cutting cycle |

---

## 7. References

1. Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985). *A Theory of the Term Structure of Interest Rates*. Econometrica, 53(2), 385–407.
2. Longstaff, F. A., & Schwartz, E. S. (1992). *Interest Rate Volatility and the Term Structure: A Two-Factor General Equilibrium Model*. Journal of Finance, 47(4), 1259–1282.
3. Brigo, D., & Mercurio, F. (2006). *Interest Rate Models — Theory and Practice* (2nd ed.). Springer Finance.
4. Duffie, D., Pan, J., & Singleton, K. (2000). *Transform Analysis and Asset Pricing for Affine Jump-Diffusions*. Econometrica, 68(6), 1343–1376.
