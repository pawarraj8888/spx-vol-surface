"""
svi_core.py — SVI calibration, arbitrage checks, and local vol computation.
Used by both hw2_svi_localvol.py (static plots) and interactive_surface.py.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ── Market constants ──────────────────────────────────────────
S     = 7101.71          # SPX spot, 20 April 2026
r     = 0.0525           # US risk-free rate
TODAY = datetime(2026, 4, 20)

# ── File config ───────────────────────────────────────────────
import os
_HERE = os.path.dirname(os.path.abspath(__file__))

# Auto-detect: files may live in same folder OR in data/ subfolder
# and may be named with spaces "spx_quotedata (1).csv" or underscores
def _find_csv(base_name):
    """Try multiple naming conventions and locations."""
    candidates = [
        os.path.join(_HERE, base_name),                          # same folder, original name
        os.path.join(_HERE, 'data', base_name),                  # data/ subfolder, original name
        os.path.join(_HERE, base_name.replace(' (', '__').replace(')','_')),  # underscores, same folder
        os.path.join(_HERE, 'data', base_name.replace(' (','__').replace(')','_')),  # underscores, data/
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

# Files as downloaded from CBOE (parentheses naming)
SLICE_CONFIG = [
    ('spx_quotedata.csv',        'Fri May 15 2026'),
    ('spx_quotedata (1).csv',    'Thu Jun 18 2026'),
    ('spx_quotedata (2).csv',    'Fri Jul 17 2026'),
    ('spx_quotedata (3).csv',    'Fri Aug 21 2026'),
    ('spx_quotedata (4).csv',    'Fri Sep 18 2026'),
    ('spx_quotedata (5).csv',    'Fri Oct 16 2026'),
    ('spx_quotedata (6).csv',    'Fri Nov 20 2026'),
    ('spx_quotedata (7).csv',    'Fri Dec 18 2026'),
    ('spx_quotedata (8).csv',    'Fri Jan 15 2027'),
]


# ═══════════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════════

_COLS = [
    'expiry','call_sym','call_last','call_net','call_bid','call_ask',
    'call_vol','call_iv','call_delta','call_gamma','call_oi',
    'strike',
    'put_sym','put_last','put_net','put_bid','put_ask',
    'put_vol','put_iv','put_delta','put_gamma','put_oi'
]

def load_csv(filename, expiry_str):
    """Load one CBOE quote CSV and filter to given expiry + standard SPX (not SPXW)."""
    path = _find_csv(filename)
    if path is None:
        raise FileNotFoundError(f"Cannot find {filename} — checked same folder and data/ subfolder")
    df = pd.read_csv(path, skiprows=3)
    df.columns = _COLS
    df = df[df['expiry'] == expiry_str].copy()
    for c in ['strike','call_bid','call_ask','call_iv','call_oi',
              'put_bid','put_ask','put_iv','put_oi']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Prefer standard monthly SPX settlement over weekly SPXW
    spx = df[~df['call_sym'].str.startswith('SPXW', na=False)]
    return spx.reset_index(drop=True) if len(spx) > 0 else df.reset_index(drop=True)


def parse_date(s):
    for fmt in ['%a %b %d %Y', '%a %b  %d %Y']:
        try: return datetime.strptime(s.strip(), fmt)
        except: pass
    return None


def get_forward(df, T):
    """
    Estimate forward price F and dividend yield q from put-call parity.
    At any strike K: C - P = (F - K) * exp(-rT)
    => F = (C - P)*exp(rT) + K
    Uses median over the 10 ATM-nearest strikes for robustness.
    """
    sub = df.copy()
    sub['d'] = (sub['strike'] - S).abs()
    sub = sub.sort_values('d')
    Fs = []
    for _, row in sub.head(10).iterrows():
        K = row['strike']
        C = (row['call_bid'] + row['call_ask']) / 2
        P = (row['put_bid']  + row['put_ask'])  / 2
        if any(np.isnan([C, P, K])) or C <= 0 or P <= 0:
            continue
        F = (C - P) * np.exp(r * T) + K
        if 0.7*S < F < 1.3*S:
            Fs.append(F)
    F = float(np.median(Fs)) if Fs else S * np.exp(r * T)
    q = float(np.clip(r - np.log(F / S) / T, 0.0, 0.05))
    F = S * np.exp((r - q) * T)   # recompute consistently
    return F, q


def extract_otm(df, F, max_spread_ratio=0.5):
    """
    Extract OTM mid implied vols:
      - Puts  where K <= F  (downside / left wing)
      - Calls where K >  F  (upside  / right wing)
    Liquidity filters: positive bid, spread/mid < max_spread_ratio, 0.01 < IV < 3.
    """
    records = []
    for _, row in df.iterrows():
        K = row['strike']
        if np.isnan(K): continue
        if K <= F:
            bid, ask, iv = row['put_bid'],  row['put_ask'],  row['put_iv']
        else:
            bid, ask, iv = row['call_bid'], row['call_ask'], row['call_iv']
        if any(np.isnan([bid, ask, iv])): continue
        if iv <= 0.01 or iv >= 3.0 or bid <= 0: continue
        mid = (bid + ask) / 2
        if mid > 0 and (ask - bid) / mid > max_spread_ratio: continue
        records.append({'strike': float(K), 'iv': float(iv)})
    if not records:
        return np.array([]), np.array([])
    res = (pd.DataFrame(records)
             .sort_values('strike')
             .drop_duplicates('strike'))
    return res['strike'].values, res['iv'].values


# ═══════════════════════════════════════════════════════════════
# SVI PARAMETERIZATION  (Gatheral 2004)
# ═══════════════════════════════════════════════════════════════
# Raw SVI in total-implied-variance space:
#
#   w(k; χ) = a + b { ρ(k-m) + √[(k-m)² + σ²] }
#
# where  k = log(K/F)  (log-moneyness)
#        w = σ²_BS · T  (total implied variance)
#
# Parameters χ = {a, b, ρ, m, σ}:
#   a     : level of variance (vertical translation of smile)
#   b     : slopes of wings (tightness)
#   ρ     : correlation / skew  (< 0 for equity left-skew)
#   m     : horizontal shift of ATM
#   σ     : ATM curvature (smoothness)
#
# Feasibility: b≥0, |ρ|<1, σ>0, a + bσ√(1-ρ²) ≥ 0

def svi(k, a, b, rho, m, sigma):
    """Raw SVI total implied variance."""
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))


def svi_to_iv(k, T, params):
    """Convert SVI total variance to Black-Scholes implied vol."""
    return np.sqrt(np.maximum(svi(k, *params), 0) / T)


def fit_svi(ks, ws):
    """
    Calibrate SVI to (log-moneyness, total-variance) data.
    Uses multi-start L-BFGS-B to avoid local minima.
    Returns best-fit params array [a, b, rho, m, sigma].
    """
    best_params = None
    best_loss   = np.inf
    np.random.seed(42)

    for _ in range(80):
        a0     = np.random.uniform(1e-6, max(np.percentile(ws, 10), 1e-4))
        b0     = np.random.uniform(0.02, 0.5)
        rho0   = np.random.uniform(-0.98, -0.05)
        m0     = np.random.uniform(ks.min(), ks.max())
        sigma0 = np.random.uniform(0.05, 0.7)

        def objective(p):
            a, b, rho, m, sigma = p
            if b <= 0 or abs(rho) >= 1 or sigma <= 0:
                return 1e10
            if a + b * sigma * np.sqrt(1 - rho**2) < -1e-9:
                return 1e10
            w = svi(ks, a, b, rho, m, sigma)
            if np.any(w <= 0):
                return 1e10
            return float(np.sum((w - ws)**2))

        bounds = [
            (1e-9, 1.0),     # a
            (1e-4, 2.0),     # b
            (-0.999, -0.001),# rho
            (-2.0,  1.0),    # m
            (1e-4,  2.0),    # sigma
        ]

        try:
            res = minimize(
                objective,
                [a0, b0, rho0, m0, sigma0],
                method='L-BFGS-B',
                bounds=bounds,
                options={'maxiter': 5000, 'ftol': 1e-15, 'gtol': 1e-10},
            )
            if res.success and res.fun < best_loss:
                best_loss   = res.fun
                best_params = res.x
        except Exception:
            continue

    return best_params


# ═══════════════════════════════════════════════════════════════
# ARBITRAGE CHECKS  (Gatheral & Jacquier 2012)
# ═══════════════════════════════════════════════════════════════

def butterfly_g(k_grid, params):
    """
    Compute Gatheral's g(k) — butterfly-arbitrage-free iff g(k) ≥ 0.
    g(k) = (1 - k·w'/(2w))² - (w')²/4·(1/w + 1/4) + w''/2
    """
    dk = 1e-5
    w0 = svi(k_grid,    *params)
    wp = svi(k_grid+dk, *params)
    wm = svi(k_grid-dk, *params)
    w1 = (wp - wm) / (2*dk)
    w2 = (wp - 2*w0 + wm) / dk**2
    return (1 - k_grid*w1/(2*w0))**2 - w1**2/4*(1/w0 + 0.25) + w2/2


def calendar_spread_ok(s1, s2, k_grid):
    """
    Check no calendar spread arbitrage between two slices.
    Requires w(k, T2) >= w(k, T1) for all k (total variance monotone in T).
    Returns (is_ok: bool, max_violation: float).
    """
    w1 = svi(k_grid, *s1['params'])
    w2 = svi(k_grid, *s2['params'])
    diff = w2 - w1
    ok   = bool(np.all(diff >= -1e-8))
    return ok, float(max(0, -diff.min()))


# ═══════════════════════════════════════════════════════════════
# LOCAL VOLATILITY  (Dupire 1994)
# ═══════════════════════════════════════════════════════════════
# Dupire formula in (k, w) coordinates (Gatheral, Ch. 1):
#
#   σ²_loc(K, T) =  ∂w/∂T
#                  ─────────────────────────────────────────
#                  (1 - k·∂w/∂k / (2w))²
#                  - (∂w/∂k)²/4 · (1/w + 1/4)
#                  + ∂²w/∂k² / 2
#
# Note: denominator = g(k) from butterfly check.
# Negative denominator ↔ butterfly arbitrage → local vol undefined.

def build_local_vol(slices, K_grid):
    """
    Build local vol surface on K_grid × T_nodes.
    Returns array shape (len(K_grid), len(slices)).
    NaN where local vol is undefined (arbitrage region or boundary).
    """
    T_nodes   = np.array([s['T'] for s in slices])
    local_vol = np.full((len(K_grid), len(T_nodes)), np.nan)
    dk        = 1e-5

    for i, K in enumerate(K_grid):
        # Total variance at this K across all maturities
        w_vals = np.array([
            float(svi(np.log(K / s['F']), *s['params']))
            for s in slices
        ])
        w_vals = np.maximum(w_vals, 1e-9)

        # Cubic spline in T for smooth dw/dT
        try:
            cs = CubicSpline(T_nodes, w_vals)
        except Exception:
            continue

        for j, s in enumerate(slices):
            # Numerator: dw/dT
            dw_dT = float(cs(s['T'], 1))
            if dw_dT <= 0:
                continue          # would imply calendar arbitrage

            # Denominator: k-derivatives from SVI (analytical)
            k_rel = np.log(K / s['F'])
            w0    = float(svi(k_rel,    *s['params']))
            wp    = float(svi(k_rel+dk, *s['params']))
            wm    = float(svi(k_rel-dk, *s['params']))
            dw    = (wp - wm) / (2*dk)
            d2w   = (wp - 2*w0 + wm) / dk**2

            denom = (
                (1 - k_rel*dw/(2*w0))**2
                - dw**2/4*(1/w0 + 0.25)
                + d2w/2
            )
            if denom < 1e-8:
                continue          # butterfly arbitrage region

            lv2 = dw_dT / denom
            if lv2 > 0:
                local_vol[i, j] = np.sqrt(lv2)

    return local_vol


# ═══════════════════════════════════════════════════════════════
# FIT ALL SLICES  (main entry point)
# ═══════════════════════════════════════════════════════════════

def fit_all_slices(verbose=True):
    """
    Load CSVs, calibrate SVI to each maturity slice.
    Returns list of slice dicts with keys:
      label, expiry, T, F, q, strikes, ks, ws, ivs, params
    """
    slices = []

    for filename, expiry_str in SLICE_CONFIG:
        try:
            df = load_csv(filename, expiry_str)
        except FileNotFoundError:
            if verbose: print(f"  File not found: {filename}")
            continue

        if len(df) == 0:
            if verbose: print(f"  No data: {expiry_str}")
            continue

        dt = parse_date(expiry_str)
        if dt is None: continue
        T  = (dt - TODAY).days / 365.0
        if T <= 1/365: continue

        F, q       = get_forward(df, T)
        strikes, ivs = extract_otm(df, F)

        if len(strikes) < 6:
            if verbose: print(f"  Too few liquid quotes: {expiry_str} (n={len(strikes)})")
            continue

        ks     = np.log(strikes / F)
        ws     = ivs**2 * T
        params = fit_svi(ks, ws)

        if params is None:
            if verbose: print(f"  Fit failed: {expiry_str}")
            continue

        rmse_bps = np.sqrt(np.mean((svi_to_iv(ks, T, params) - ivs)**2)) * 10000

        if verbose:
            a, b, rho, m, sig = params
            print(f"  {expiry_str}  T={T:.3f}y  F={F:.1f}  q={q:.4f}  n={len(strikes)}")
            print(f"    a={a:.5f} b={b:.4f} rho={rho:.4f} m={m:.5f} σ={sig:.5f}  "
                  f"RMSE={rmse_bps:.1f}bps")

        slices.append(dict(
            label   = dt.strftime('%b%y'),
            expiry  = expiry_str,
            T       = T,
            F       = F,
            q       = q,
            strikes = strikes,
            ks      = ks,
            ws      = ws,
            ivs     = ivs,
            params  = params,
            rmse    = rmse_bps,
        ))

    return slices
