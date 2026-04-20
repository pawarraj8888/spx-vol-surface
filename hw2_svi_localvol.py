"""
=============================================================
Advanced Equity Derivatives - Homework 2
SVI Implied Volatility Surface + Local Volatility (Dupire)

Author: Raj Pawar
Data:   CBOE delayed quotes, SPX options, 20 April 2026
Method: Gatheral (2004) raw SVI parameterization
        Dupire (1994) local volatility formula
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline
from datetime import datetime
import warnings, os
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION  
# ─────────────────────────────────────────────
S     = 7101.71          # SPX spot price (from CBOE header, 20 Apr 2026)
r     = 0.0525           # US risk-free rate (approx 5.25% SOFR)
TODAY = datetime(2026, 4, 20)
OUTPUT_DIR = '.'         

# CSV files — one per expiry month
# Update paths if CSVs are in a different folder
CSV_FILES = [
    'spx_quotedata.csv',
    'spx_quotedata (1).csv',
    'spx_quotedata (2).csv',
    'spx_quotedata (3).csv',
    'spx_quotedata (4).csv',
    'spx_quotedata (5).csv',
    'spx_quotedata (6).csv',
    'spx_quotedata (7).csv',
    'spx_quotedata (8).csv',
]

# For each CSV, which expiry to use (standard monthly = highest liquidity)
TARGET_EXPIRIES = [
    'Fri May 15 2026',
    'Thu Jun 18 2026',
    'Fri Jul 17 2026',
    'Fri Aug 21 2026',
    'Fri Sep 18 2026',
    'Fri Oct 16 2026',
    'Fri Nov 20 2026',
    'Fri Dec 18 2026',
    'Fri Jan 15 2027',
]

# ─────────────────────────────────────────────
# STEP 1: LOAD AND CLEAN CBOE DATA
# ─────────────────────────────────────────────

def load_csv(filepath):
    """Read CBOE quote_table CSV. Returns cleaned DataFrame."""
    df = pd.read_csv(filepath, skiprows=3)
    df.columns = [
        'expiry','call_sym','call_last','call_net','call_bid','call_ask',
        'call_vol','call_iv','call_delta','call_gamma','call_oi',
        'strike',
        'put_sym','put_last','put_net','put_bid','put_ask',
        'put_vol','put_iv','put_delta','put_gamma','put_oi'
    ]
    # Drop header repeat rows
    df = df[df['expiry'].notna() & (df['expiry'] != 'Expiration Date')]

    # Numeric conversions
    for col in ['strike','call_bid','call_ask','call_iv','call_oi',
                'put_bid','put_ask','put_iv','put_oi']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Prefer standard SPX over weekly SPXW (higher OI, standard settlement)
    df['is_spxw'] = df['call_sym'].str.startswith('SPXW', na=False)
    spx = df[~df['is_spxw']]
    if len(spx) > 0:
        return spx.reset_index(drop=True)
    return df.reset_index(drop=True)   # fallback if only SPXW available


def parse_date(s):
    for fmt in ['%a %b %d %Y', '%a %b  %d %Y']:
        try:
            return datetime.strptime(s.strip(), fmt)
        except:
            pass
    return None


def get_forward(df, expiry_str, T):
    """
    Estimate forward price F and dividend yield q from put-call parity.
    At ATM: C - P = (F - K) * exp(-rT)
    => F = (C - P) * exp(rT) + K
    """
    sub = df[df['expiry'] == expiry_str].copy()
    sub['atm_dist'] = (sub['strike'] - S).abs()
    sub = sub.sort_values('atm_dist')

    F_estimates = []
    for _, row in sub.head(10).iterrows():
        K = row['strike']
        C_mid = (row['call_bid'] + row['call_ask']) / 2
        P_mid = (row['put_bid']  + row['put_ask'])  / 2
        if any(np.isnan([C_mid, P_mid, K])) or C_mid <= 0 or P_mid <= 0:
            continue
        F = (C_mid - P_mid) * np.exp(r * T) + K
        if 0.7*S < F < 1.3*S:       # sanity check
            F_estimates.append(F)

    if F_estimates:
        F = float(np.median(F_estimates))
    else:
        F = S * np.exp(r * T)       # fallback: assume q=0

    q = r - np.log(F / S) / T
    q = float(np.clip(q, 0.0, 0.05))
    F = S * np.exp((r - q) * T)    # recompute consistently
    return F, q


def extract_otm_ivs(df, expiry_str, F, max_spread_ratio=0.5):
    """
    Extract OTM implied vols:
      - Puts  for K < F  (OTM puts)
      - Calls for K > F  (OTM calls)
    Filters:
      - IV must be positive and < 3.0 (300%)
      - Bid > 0 (has a real bid)
      - Bid-ask spread / mid < max_spread_ratio (liquidity filter)
    Returns arrays: strikes, ivs (already as decimals e.g. 0.20)
    """
    sub = df[df['expiry'] == expiry_str].copy()
    records = []

    for _, row in sub.iterrows():
        K = row['strike']
        if np.isnan(K):
            continue

        if K <= F:
            # OTM put
            bid, ask, iv = row['put_bid'], row['put_ask'], row['put_iv']
        else:
            # OTM call
            bid, ask, iv = row['call_bid'], row['call_ask'], row['call_iv']

        if any(np.isnan([bid, ask, iv])):
            continue
        if iv <= 0.01 or iv >= 3.0:
            continue
        if bid <= 0:
            continue
        mid = (bid + ask) / 2
        if mid > 0 and (ask - bid) / mid > max_spread_ratio:
            continue

        records.append({'strike': K, 'iv': iv})

    if not records:
        return np.array([]), np.array([])

    res = (pd.DataFrame(records)
             .sort_values('strike')
             .drop_duplicates('strike')
             .reset_index(drop=True))

    return res['strike'].values, res['iv'].values


# ─────────────────────────────────────────────
# STEP 2: SVI PARAMETERIZATION (Gatheral 2004)
# ─────────────────────────────────────────────
# Raw SVI in total implied variance space:
#   w(k) = a + b * { rho*(k-m) + sqrt((k-m)^2 + sigma^2) }
# where k = log(K/F) is log-moneyness
#       w = sigma_BS^2 * T is total implied variance
# Parameters:
#   a     : overall variance level
#   b     : wings slope
#   rho   : skew (correlation, negative for equity)
#   m     : ATM shift
#   sigma : smoothness of ATM region

def svi(k, a, b, rho, m, sigma):
    """Raw SVI total implied variance."""
    return a + b * (rho*(k - m) + np.sqrt((k - m)**2 + sigma**2))


def svi_to_iv(k, T, params):
    """Convert SVI total variance to implied vol."""
    w = svi(k, *params)
    return np.sqrt(np.maximum(w, 0) / T)


def fit_svi(ks, ws):
    """
    Calibrate SVI to a slice of (log-moneyness, total-variance) points.
    Uses multi-start L-BFGS-B to avoid local minima.
    Constraints from Gatheral:
      b >= 0, |rho| < 1, sigma > 0
      a + b*sigma*sqrt(1-rho^2) >= 0  (ensures w >= 0 everywhere)
    """
    best_params, best_loss = None, np.inf
    np.random.seed(42)

    for _ in range(60):
        a0     = np.random.uniform(1e-5, np.percentile(ws, 10))
        b0     = np.random.uniform(0.02, 0.4)
        rho0   = np.random.uniform(-0.98, -0.1)
        m0     = np.random.uniform(ks.min(), ks.max())
        sigma0 = np.random.uniform(0.05, 0.6)

        def objective(p):
            a, b, rho, m, sigma = p
            # Parameter feasibility
            if b <= 0 or abs(rho) >= 1 or sigma <= 0:
                return 1e10
            if a + b*sigma*np.sqrt(1 - rho**2) < -1e-9:
                return 1e10
            w_fit = svi(ks, a, b, rho, m, sigma)
            if np.any(w_fit <= 0):
                return 1e10
            return np.sum((w_fit - ws)**2)

        bounds = [
            (1e-9, 1.0),    # a
            (1e-4, 2.0),    # b
            (-0.999, -0.001),# rho (negative = left skew, standard for equity)
            (-2.0, 1.0),    # m
            (1e-4, 2.0),    # sigma
        ]

        try:
            res = minimize(objective, [a0, b0, rho0, m0, sigma0],
                           method='L-BFGS-B', bounds=bounds,
                           options={'maxiter': 5000, 'ftol': 1e-15, 'gtol': 1e-10})
            if res.fun < best_loss and res.fun < 1e8:
                best_loss = res.fun
                best_params = res.x
        except:
            continue

    return best_params


# ─────────────────────────────────────────────
# STEP 3: ARBITRAGE CHECKS (Gatheral 2012)
# ─────────────────────────────────────────────

def butterfly_check(k_grid, params):
    """
    Gatheral's g(k) function — butterfly arbitrage free iff g(k) >= 0 for all k.
    g(k) = (1 - k*w'/(2w))^2 - (w')^2/4*(1/w + 1/4) + w''/2
    """
    dk = 1e-5
    w0 = svi(k_grid, *params)
    w1 = (svi(k_grid+dk, *params) - svi(k_grid-dk, *params)) / (2*dk)
    w2 = (svi(k_grid+dk, *params) - 2*w0 + svi(k_grid-dk, *params)) / dk**2
    g  = (1 - k_grid*w1/(2*w0))**2 - w1**2/4*(1/w0 + 0.25) + w2/2
    return g


def calendar_spread_check(slices, k_grid):
    """
    Calendar spread free iff dw/dT >= 0 for all k.
    Equivalent: total variance w(k,T) must be non-decreasing in T for each k.
    Returns list of (pair_label, has_violation, max_crossing_amount)
    """
    results = []
    for i in range(len(slices)-1):
        s1, s2 = slices[i], slices[i+1]
        w1 = svi(k_grid, *s1['params'])
        w2 = svi(k_grid, *s2['params'])
        diff = w2 - w1
        violation = bool(np.any(diff < 0))
        results.append({
            'pair'     : f"{s1['label']} → {s2['label']}",
            'violation': violation,
            'max_cross': float(np.max(-diff)) if violation else 0.0,
        })
    return results


# ─────────────────────────────────────────────
# STEP 4: LOCAL VOLATILITY (Dupire 1994)
# ─────────────────────────────────────────────
# Dupire in total-variance / log-moneyness form (Gatheral, Ch.1):
#
#   sigma_loc^2(K,T) = dw/dT  /  [ (1 - k/(2w)*dw/dk)^2
#                                  - (dw/dk)^2/4*(1/w + 1/4)
#                                  + d2w/dk2/2 ]
#
# Numerator:  dw/dT  computed by cubic spline interpolation across T
# Denominator: same as butterfly g(k) — note: g(k) >= 0 means denom >= 0

def build_local_vol(slices, K_grid):
    """
    Build local vol surface on (K_grid, T_nodes) grid.
    Returns local_vol array shape (len(K_grid), len(slices)).
    """
    T_nodes = np.array([s['T'] for s in slices])
    n_K     = len(K_grid)
    n_T     = len(T_nodes)
    local_vol = np.full((n_K, n_T), np.nan)

    dk = 1e-5

    for i, K in enumerate(K_grid):
        # Build w(K) vs T using each slice's SVI at log-moneyness relative to that slice's forward
        w_vals = np.array([
            float(svi(np.log(K / s['F']), *s['params']))
            for s in slices
        ])
        w_vals = np.maximum(w_vals, 1e-9)

        # Cubic spline in T direction for dw/dT
        try:
            cs = CubicSpline(T_nodes, w_vals)
        except:
            continue

        for j, s in enumerate(slices):
            T     = s['T']
            k_rel = np.log(K / s['F'])

            # Numerator: dw/dT from spline
            dw_dT = float(cs(T, 1))
            if dw_dT <= 0:
                continue     # calendar arbitrage would exist here

            # Denominator: k-derivatives from SVI analytical form
            w0 = float(svi(k_rel,    *s['params']))
            wp = float(svi(k_rel+dk, *s['params']))
            wm = float(svi(k_rel-dk, *s['params']))

            dw_dk   = (wp - wm) / (2*dk)
            d2w_dk2 = (wp - 2*w0 + wm) / dk**2

            denom = ((1 - k_rel*dw_dk/(2*w0))**2
                     - dw_dk**2/4*(1/w0 + 0.25)
                     + d2w_dk2/2)

            if denom < 1e-8:
                continue     # butterfly arbitrage region

            lv2 = dw_dT / denom
            if lv2 > 0:
                local_vol[i, j] = np.sqrt(lv2)

    return local_vol


# ─────────────────────────────────────────────
# STEP 5: PLOTTING
# ─────────────────────────────────────────────

def plot_svi_fits(slices, outpath):
    n     = len(slices)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.5*nrows))
    axes  = axes.flatten()
    cols  = cm.plasma(np.linspace(0.15, 0.90, n))

    for idx, s in enumerate(slices):
        ax = axes[idx]
        T, ks, ivs, params = s['T'], s['ks'], s['ivs'], s['params']

        k_plot  = np.linspace(ks.min()-0.05, ks.max()+0.05, 400)
        iv_plot = svi_to_iv(k_plot, T, params) * 100

        ax.plot(k_plot, iv_plot, color=cols[idx], lw=2, label='SVI fit')
        ax.scatter(ks, ivs*100, color='black', s=20, zorder=5,
                   label='Market OTM mid')
        ax.set_title(f"{s['label']}   T = {T:.3f}y", fontsize=10)
        ax.set_xlabel('Log-moneyness  k = log(K/F)', fontsize=8)
        ax.set_ylabel('Implied Vol (%)', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    for idx in range(n, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('SVI Calibration to SPX OTM Options — CBOE 20 Apr 2026',
                 fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()


def plot_iv_surface(slices, outpath):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    T_vals   = np.array([s['T'] for s in slices])
    k_common = np.linspace(-0.55, 0.30, 300)
    n        = len(slices)

    # Left: heatmap
    IV_mat = np.zeros((len(k_common), n))
    for j, s in enumerate(slices):
        IV_mat[:, j] = svi_to_iv(k_common, s['T'], s['params']) * 100

    ax = axes[0]
    im = ax.contourf(T_vals, k_common, IV_mat, levels=35, cmap='RdYlGn_r')
    plt.colorbar(im, ax=ax, label='Implied Vol (%)')
    ax.axhline(0, color='white', lw=1, ls='--', alpha=0.7, label='ATM (k=0)')
    ax.set_xlabel('Time to Expiry (years)')
    ax.set_ylabel('Log-moneyness k')
    ax.set_title('Implied Volatility Surface (SVI)')
    ax.legend(fontsize=8)

    # Right: ATM term structure
    ax = axes[1]
    atm_vols = [svi_to_iv(0.0, s['T'], s['params'])*100 for s in slices]
    ax.plot(T_vals, atm_vols, 'o-', color='steelblue', lw=2, ms=7)
    for i, s in enumerate(slices):
        ax.annotate(s['label'], (T_vals[i], atm_vols[i]),
                    textcoords='offset points', xytext=(4,4), fontsize=7)
    ax.set_xlabel('Time to Expiry (years)')
    ax.set_ylabel('ATM Implied Vol (%)')
    ax.set_title('ATM Volatility Term Structure')
    ax.grid(True, alpha=0.3)

    plt.suptitle('SPX Implied Volatility Surface — SVI Fit', fontsize=13)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()


def plot_arbitrage_checks(slices, outpath):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    k_check  = np.linspace(-0.55, 0.30, 600)
    n        = len(slices)
    cols     = cm.tab10(np.linspace(0, 1, n))

    # Left: butterfly check (g(k) >= 0)
    ax   = axes[0]
    any_bf = False
    for i, s in enumerate(slices):
        g = butterfly_check(k_check, s['params'])
        ok = not np.any(g < 0)
        if not ok:
            any_bf = True
        ax.plot(k_check, g, color='green' if ok else 'red',
                lw=1.5, label=s['label'])
    ax.axhline(0, color='black', lw=1.5, ls='--', label='g=0 boundary')
    ax.set_xlabel('Log-moneyness k')
    ax.set_ylabel('g(k)')
    ax.set_title("Butterfly Arbitrage Check\ng(k) ≥ 0 required everywhere")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    status = '✗  Violations detected' if any_bf else '✓  All slices butterfly-free'
    ax.text(0.03, 0.05, status, transform=ax.transAxes, fontsize=10,
            fontweight='bold', color='red' if any_bf else 'darkgreen')

    # Right: calendar spread (total variance monotone in T)
    ax     = axes[1]
    any_cs = False
    cs_res = calendar_spread_check(slices, k_check)
    for j, s in enumerate(slices):
        w = svi(k_check, *s['params'])
        ax.plot(k_check, w, color=cols[j], lw=1.5, label=s['label'])
    for res in cs_res:
        if res['violation']:
            any_cs = True
    ax.set_xlabel('Log-moneyness k')
    ax.set_ylabel('Total Implied Variance w(k,T)')
    ax.set_title("Calendar Spread Check\nw(k,T) must increase with T")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)
    status2 = '✗  Calendar violations' if any_cs else '✓  No calendar spread arbitrage'
    ax.text(0.03, 0.05, status2, transform=ax.transAxes, fontsize=10,
            fontweight='bold', color='red' if any_cs else 'darkgreen')

    plt.suptitle('Static Arbitrage Checks — SPX SVI Surface', fontsize=13)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()

    # Print calendar results
    print("\n  Calendar spread check results:")
    for res in cs_res:
        sym = "✗ VIOLATION" if res['violation'] else "✓ ok"
        print(f"    {res['pair']:30s}  {sym}")


def plot_local_vol(slices, outpath):
    K_grid    = np.linspace(S * 0.68, S * 1.32, 120)
    T_vals    = np.array([s['T'] for s in slices])
    local_vol = build_local_vol(slices, K_grid)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    n         = len(slices)
    slice_cols= cm.plasma(np.linspace(0.1, 0.9, n))

    # Left: heatmap
    ax    = axes[0]
    lv_pct = local_vol.T * 100          # shape (n_T, n_K)
    lv_pct[lv_pct > 80]  = np.nan
    lv_pct[lv_pct < 2]   = np.nan
    KK, TT = np.meshgrid(K_grid, T_vals)
    im = ax.contourf(KK, TT, lv_pct, levels=30, cmap='RdYlGn_r')
    plt.colorbar(im, ax=ax, label='Local Vol (%)')
    ax.axvline(S, color='white', lw=1.2, ls='--', alpha=0.8, label=f'ATM S={S:.0f}')
    ax.set_xlabel('Strike K')
    ax.set_ylabel('Time to Expiry (years)')
    ax.set_title('Local Volatility Surface — Dupire Formula')
    ax.legend(fontsize=8)

    # Right: slices at each maturity
    ax = axes[1]
    for j, s in enumerate(slices):
        lv = local_vol[:, j] * 100
        ok = ~np.isnan(lv) & (lv > 2) & (lv < 80)
        if ok.sum() > 3:
            ax.plot(K_grid[ok], lv[ok], color=slice_cols[j],
                    lw=1.8, label=s['label'])
    ax.axvline(S, color='gray', lw=1, ls='--', alpha=0.5)
    ax.set_xlabel('Strike K')
    ax.set_ylabel('Local Vol (%)')
    ax.set_title('Local Vol Slices at Each Maturity')
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.suptitle('Dupire Local Volatility Surface — SPX', fontsize=13)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight')
    plt.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 65)
    print("SPX SVI + Local Vol — Advanced Equity Derivatives HW2")
    print(f"Spot S={S}  r={r}  Date={TODAY.date()}")
    print("=" * 65)

    slices = []

    for csv_file, target_exp in zip(CSV_FILES, TARGET_EXPIRIES):
        # Resolve path (look in same dir as script, then uploads)
        if not os.path.exists(csv_file):
            alt = os.path.join('/mnt/user-data/uploads', csv_file)
            if os.path.exists(alt):
                csv_file = alt
            else:
                print(f"  File not found: {csv_file} — skipping")
                continue

        df      = load_csv(csv_file)
        avail   = df['expiry'].unique()

        # Pick target expiry, fall back to most liquid if not found
        expiry_str = target_exp if target_exp in avail else None
        if expiry_str is None:
            # Pick expiry with most open interest
            best, best_oi = None, -1
            for exp in avail:
                sub = df[df['expiry'] == exp]
                oi  = sub['call_oi'].sum() + sub['put_oi'].sum()
                if oi > best_oi:
                    best_oi, best = oi, exp
            expiry_str = best

        exp_dt = parse_date(expiry_str)
        if exp_dt is None:
            print(f"  Cannot parse date: {expiry_str}")
            continue

        T = (exp_dt - TODAY).days / 365.0
        if T <= 1/365:
            print(f"  Skipping expired/same-day: {expiry_str}")
            continue

        # Forward and dividend from put-call parity
        F, q = get_forward(df, expiry_str, T)

        # OTM implied vols
        strikes, ivs = extract_otm_ivs(df, expiry_str, F)
        if len(strikes) < 6:
            print(f"  Too few liquid quotes for {expiry_str} ({len(strikes)}) — skipping")
            continue

        # Log-moneyness and total variance
        ks = np.log(strikes / F)
        ws = ivs**2 * T

        print(f"\n{expiry_str}  T={T:.3f}y  F={F:.1f}  q={q:.4f}  n={len(strikes)}")

        params = fit_svi(ks, ws)
        if params is None:
            print("  FIT FAILED")
            continue

        a, b, rho, m, sigma = params
        rmse_bps = np.sqrt(np.mean((svi_to_iv(ks,T,params) - ivs)**2)) * 10000
        print(f"  a={a:.5f} b={b:.4f} rho={rho:.4f} m={m:.5f} sigma={sigma:.5f}")
        print(f"  RMSE = {rmse_bps:.1f} vol bps")

        slices.append({
            'label'  : exp_dt.strftime('%b%y'),
            'expiry' : expiry_str,
            'T'      : T,
            'F'      : F,
            'q'      : q,
            'strikes': strikes,
            'ks'     : ks,
            'ws'     : ws,
            'ivs'    : ivs,
            'params' : params,
        })

    if len(slices) < 3:
        print("\nNeed at least 3 slices — check CSV files.")
        return

    print(f"\n{'='*65}")
    print(f"Successfully calibrated {len(slices)} slices")
    print(f"{'='*65}\n")

    # Plots
    print("Generating plots...")

    p1 = os.path.join(OUTPUT_DIR, 'svi_fit.png')
    p2 = os.path.join(OUTPUT_DIR, 'svi_surface.png')
    p3 = os.path.join(OUTPUT_DIR, 'arbitrage_check.png')
    p4 = os.path.join(OUTPUT_DIR, 'local_vol.png')

    plot_svi_fits(slices, p1);          print(f"  Saved: {p1}")
    plot_iv_surface(slices, p2);        print(f"  Saved: {p2}")
    plot_arbitrage_checks(slices, p3);  print(f"  Saved: {p3}")
    plot_local_vol(slices, p4);         print(f"  Saved: {p4}")

    # Summary table
    print(f"\n{'='*70}")
    print("FITTED SVI PARAMETERS SUMMARY")
    print(f"{'='*70}")
    print(f"{'Slice':<8} {'T':>6} {'q%':>6} {'a':>9} {'b':>7} {'rho':>7} {'m':>9} {'sig':>7} {'RMSE(bps)':>10}")
    print("-"*70)
    for s in slices:
        a,b,rho,m,sig = s['params']
        rmse = np.sqrt(np.mean((svi_to_iv(s['ks'],s['T'],s['params'])-s['ivs'])**2))*10000
        print(f"{s['label']:<8} {s['T']:>6.3f} {s['q']*100:>6.2f} "
              f"{a:>9.5f} {b:>7.4f} {rho:>7.4f} {m:>9.5f} {sig:>7.4f} {rmse:>10.1f}")

    print(f"\nAll outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("\nDone.")


if __name__ == '__main__':
    main()
