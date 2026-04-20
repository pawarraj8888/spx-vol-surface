# SPX Volatility Surface — SVI Calibration & Dupire Local Vol

**NYU MFE — Advanced Equity Derivatives, Homework 2**  
*Raj Pawar, April 2026*
Live Dashboard: https://web-production-fafc9.up.railway.app
---

## Overview

End-to-end pipeline for building an implied and local volatility surface on the S&P 500 index using real CBOE options data.

**Methodology:**
- **Implied vol surface** — Gatheral (2004) raw SVI parameterization, calibrated slice-by-slice to OTM SPX options
- **Local vol surface** — Dupire (1994) formula applied to the fitted SVI surface
- **Arbitrage checks** — butterfly (Gatheral g(k) ≥ 0) and calendar spread (total variance monotone in T)
- **Dividend yield** — extracted from put-call parity at ATM strikes

**Data:** CBOE delayed quotes, 20 April 2026. 9 monthly expiries: May 2026 – Jan 2027.  
**Spot:** S = 7101.71 | **Rate:** r = 5.25% | **Dividend yield:** q ≈ 2.0% (from put-call parity)

---

## Results

| Slice  | T (y) | q%   | b      | ρ       | RMSE (bps) |
|--------|-------|------|--------|---------|------------|
| May26  | 0.068 | 1.77 | 0.0373 | -0.9990 | 88         |
| Jun26  | 0.162 | 2.04 | 0.0612 | -0.9990 | 123        |
| Jul26  | 0.241 | 2.04 | 0.0787 | -0.9990 | 139        |
| Aug26  | 0.337 | 2.07 | 0.0954 | -0.9990 | 151        |
| Sep26  | 0.414 | 2.14 | 0.1015 | -0.9990 | 138        |
| Oct26  | 0.490 | 2.08 | 0.1108 | -0.9990 | 138        |
| Nov26  | 0.586 | 2.10 | 0.1176 | -0.9990 | 115        |
| Dec26  | 0.663 | 2.12 | 0.1251 | -0.9990 | 134        |
| Jan27  | 0.740 | 2.00 | 0.1318 | -0.9990 | 137        |

**Key observations:**
- ρ ≈ −0.999 across all maturities — captures SPX's steep left skew (puts expensive)
- b increases monotonically with T — longer-dated options price more vol-of-vol
- No butterfly or calendar spread arbitrage violations
- Local vol skew ≈ 2× implied vol skew (standard Dupire result)

---

## Files

```
spx-vol-surface/
├── svi_core.py              # Core module: data loading, SVI fit, Dupire local vol
├── hw2_svi_localvol.py      # Static plots (submission)
├── interactive_surface.py   # Interactive 3D HTML visualization
├── requirements.txt
├── data/
│   ├── spx_quotedata.csv        # May 2026
│   ├── spx_quotedata__1_.csv    # Jun 2026
│   └── ...                      # through Jan 2027
└── outputs/
    ├── svi_fit.png
    ├── svi_surface.png
    ├── arbitrage_check.png
    ├── local_vol.png
    └── vol_surface_interactive.html
```

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Static plots (for submission)
python hw2_svi_localvol.py

# Interactive 3D surface (HTML)
python interactive_surface.py
# Then open outputs/vol_surface_interactive.html in your browser
```

**Note on data file names:** CBOE downloads files as `spx_quotedata (1).csv` etc.  
Either rename them to match the `data/` folder naming (`spx_quotedata__1_.csv`)  
or update `SLICE_CONFIG` in `svi_core.py`.

---

## Theory

### SVI Parameterization (Gatheral 2004)

The raw SVI parameterizes **total implied variance** w(k) = σ²_BS · T as a function of log-moneyness k = log(K/F):

$$w(k;\chi) = a + b\left\{\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2}\right\}$$

Parameters χ = {a, b, ρ, m, σ}:
- **a** — overall variance level
- **b** — wing slopes (vol-of-vol)
- **ρ** — skew correlation (negative = left skew for equity)
- **m** — ATM shift
- **σ** — ATM curvature / smoothness

Feasibility constraints: b ≥ 0, |ρ| < 1, σ > 0, a + bσ√(1−ρ²) ≥ 0

### Arbitrage Conditions

**Butterfly-free** (Gatheral & Jacquier 2012): g(k) ≥ 0 for all k, where

$$g(k) = \left(1 - \frac{k\,w'}{2w}\right)^2 - \frac{(w')^2}{4}\left(\frac{1}{w} + \frac{1}{4}\right) + \frac{w''}{2}$$

**Calendar-spread-free**: ∂w/∂T ≥ 0 — total variance non-decreasing in T.

### Dupire Local Vol (1994)

$$\sigma^2_{\text{loc}}(K,T) = \frac{\partial w/\partial T}{\left(1 - \dfrac{k}{2w}\dfrac{\partial w}{\partial k}\right)^2 - \dfrac{(\partial w/\partial k)^2}{4}\left(\dfrac{1}{w}+\dfrac{1}{4}\right) + \dfrac{\partial^2 w/\partial k^2}{2}}$$

The denominator equals g(k) — so butterfly-free surfaces guarantee a well-defined local vol.  
∂w/∂T is computed via cubic spline interpolation across maturities.

---

## References

- Gatheral, J. (2004). *A parsimonious arbitrage-free implied volatility parameterization.* Global Derivatives.
- Gatheral, J. & Jacquier, A. (2012). *Arbitrage-free SVI volatility surfaces.* SSRN.
- Dupire, B. (1994). *Pricing with a smile.* Risk Magazine.
- Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide.* Wiley.
