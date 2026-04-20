"""
hw2_svi_localvol.py
Advanced Equity Derivatives — Homework 2
NYU MFE, April 2026

Produces 4 publication-quality plots:
  1. svi_fit.png          — SVI calibration vs market quotes per slice
  2. svi_surface.png      — Implied vol surface heatmap + ATM term structure
  3. arbitrage_check.png  — Butterfly g(k) and calendar spread checks
  4. local_vol.png        — Dupire local vol surface

Run:  python hw2_svi_localvol.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import os, sys

# ── allow running from any directory ─────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svi_core import (
    S, fit_all_slices, svi, svi_to_iv,
    butterfly_g, calendar_spread_ok, build_local_vol
)

OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT, exist_ok=True)

# ── style ─────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor' : '#0f0f1a',
    'axes.facecolor'   : '#161625',
    'axes.edgecolor'   : '#333355',
    'axes.labelcolor'  : '#ccccdd',
    'xtick.color'      : '#888899',
    'ytick.color'      : '#888899',
    'text.color'       : '#ccccdd',
    'grid.color'       : '#222235',
    'grid.linewidth'   : 0.6,
    'font.family'      : 'monospace',
    'axes.titlesize'   : 11,
    'axes.labelsize'   : 9,
})

PALETTE = [
    '#e63946','#f4a261','#2a9d8f','#457b9d','#6a4c93',
    '#f77f00','#4cc9f0','#b5179e','#80b918'
]


# ══════════════════════════════════════════════════════════════
# PLOT 1 — SVI fits vs market
# ══════════════════════════════════════════════════════════════
def plot_svi_fits(slices, outpath):
    n     = len(slices)
    ncols = 3
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4.5*nrows),
                             facecolor='#0f0f1a')

    for idx, s in enumerate(slices):
        ax  = axes.flat[idx]
        T   = s['T']
        col = PALETTE[idx % len(PALETTE)]

        k_plot  = np.linspace(s['ks'].min()-0.05, s['ks'].max()+0.05, 500)
        iv_plot = svi_to_iv(k_plot, T, s['params']) * 100

        ax.plot(k_plot, iv_plot, color=col, lw=2, label='SVI fit')
        ax.scatter(s['ks'], s['ivs']*100, color='white', s=12,
                   zorder=5, alpha=0.7, label='Market OTM mid')

        rmse = s['rmse']
        ax.set_title(f"{s['label']}   T={T:.3f}y   RMSE={rmse:.0f}bps",
                     color=col, fontsize=10)
        ax.set_xlabel('Log-moneyness  k = log(K/F)')
        ax.set_ylabel('Implied Vol (%)')
        ax.legend(fontsize=7, framealpha=0.3)
        ax.grid(True)

    for idx in range(n, len(axes.flat)):
        axes.flat[idx].set_visible(False)

    fig.suptitle(
        'SVI Calibration — SPX OTM Options\nCBOE Delayed Quotes, 20 April 2026  |  '
        f'Spot S = {S:.0f}',
        fontsize=13, color='white', y=1.01
    )
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"  Saved: {outpath}")


# ══════════════════════════════════════════════════════════════
# PLOT 2 — Implied vol surface + ATM term structure
# ══════════════════════════════════════════════════════════════
def plot_iv_surface(slices, outpath):
    n        = len(slices)
    T_vals   = np.array([s['T'] for s in slices])
    k_common = np.linspace(-0.55, 0.25, 300)

    IV_mat = np.zeros((len(k_common), n))
    for j, s in enumerate(slices):
        IV_mat[:, j] = svi_to_iv(k_common, s['T'], s['params']) * 100

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor='#0f0f1a')

    # heatmap
    ax = axes[0]
    im = ax.contourf(T_vals, k_common, IV_mat, levels=35, cmap='RdYlGn_r')
    cb = plt.colorbar(im, ax=ax)
    cb.set_label('Implied Vol (%)', color='#ccccdd')
    cb.ax.yaxis.set_tick_params(color='#ccccdd')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#ccccdd')
    ax.axhline(0, color='white', lw=1, ls='--', alpha=0.5, label='ATM (k=0)')
    ax.set_xlabel('Time to Expiry (years)')
    ax.set_ylabel('Log-moneyness  k')
    ax.set_title('Implied Volatility Surface (SVI)')
    ax.legend(fontsize=8)
    ax.grid(True)

    # ATM term structure
    ax = axes[1]
    atm = [svi_to_iv(0.0, s['T'], s['params'])*100 for s in slices]
    ax.plot(T_vals, atm, 'o-', color='#4cc9f0', lw=2, ms=7)
    for i, s in enumerate(slices):
        ax.annotate(s['label'], (T_vals[i], atm[i]),
                    textcoords='offset points', xytext=(5, 4),
                    fontsize=7, color=PALETTE[i % len(PALETTE)])
    ax.set_xlabel('Time to Expiry (years)')
    ax.set_ylabel('ATM Implied Vol (%)')
    ax.set_title('ATM Volatility Term Structure')
    ax.grid(True)

    fig.suptitle('SPX Implied Volatility Surface — SVI', fontsize=13,
                 color='white')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"  Saved: {outpath}")


# ══════════════════════════════════════════════════════════════
# PLOT 3 — Arbitrage checks
# ══════════════════════════════════════════════════════════════
def plot_arbitrage(slices, outpath):
    k_check = np.linspace(-0.55, 0.25, 600)
    n       = len(slices)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor='#0f0f1a')

    # ── butterfly: g(k) >= 0 ──
    ax     = axes[0]
    any_bf = False
    for i, s in enumerate(slices):
        g   = butterfly_g(k_check, s['params'])
        ok  = not np.any(g < -1e-6)
        col = '#2a9d8f' if ok else '#e63946'
        if not ok: any_bf = True
        ax.plot(k_check, g, color=col, lw=1.5, label=s['label'])
    ax.axhline(0, color='white', lw=1.5, ls='--', alpha=0.7)
    ax.fill_between(k_check, 0, -0.01,
                    color='#e63946', alpha=0.08, label='Arbitrage zone')
    ax.set_xlabel('Log-moneyness  k')
    ax.set_ylabel('g(k)')
    ax.set_title('Butterfly Arbitrage Check\ng(k) ≥ 0 required everywhere')
    ax.legend(fontsize=7, ncol=2, framealpha=0.2)
    ax.grid(True)
    msg = '✗  Violations detected' if any_bf else '✓  All slices butterfly-free'
    ax.text(0.03, 0.06, msg, transform=ax.transAxes, fontsize=10,
            fontweight='bold',
            color='#e63946' if any_bf else '#2a9d8f')

    # ── calendar spread: w monotone in T ──
    ax      = axes[1]
    any_cs  = False
    cols_cs = cm.plasma(np.linspace(0.1, 0.9, n))
    for j, s in enumerate(slices):
        w = svi(k_check, *s['params'])
        ax.plot(k_check, w, color=cols_cs[j], lw=1.5, label=s['label'])
    for i in range(n-1):
        ok, cross = calendar_spread_ok(slices[i], slices[i+1], k_check)
        if not ok:
            any_cs = True
            print(f"  CALENDAR VIOLATION: {slices[i]['label']} → "
                  f"{slices[i+1]['label']}  max={cross:.5f}")
        else:
            print(f"  {slices[i]['label']} → {slices[i+1]['label']}  ✓")
    ax.set_xlabel('Log-moneyness  k')
    ax.set_ylabel('Total Variance  w(k, T)')
    ax.set_title('Calendar Spread Check\nw(k,T) must increase with T')
    ax.legend(fontsize=7, ncol=2, framealpha=0.2)
    ax.grid(True)
    msg2 = '✗  Calendar violations' if any_cs else '✓  No calendar spread arbitrage'
    ax.text(0.03, 0.06, msg2, transform=ax.transAxes, fontsize=10,
            fontweight='bold',
            color='#e63946' if any_cs else '#2a9d8f')

    fig.suptitle('Static Arbitrage Checks — SPX SVI Surface', fontsize=13,
                 color='white')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"  Saved: {outpath}")


# ══════════════════════════════════════════════════════════════
# PLOT 4 — Local vol surface (Dupire)
# ══════════════════════════════════════════════════════════════
def plot_local_vol(slices, outpath):
    K_grid    = np.linspace(S*0.68, S*1.32, 120)
    T_vals    = np.array([s['T'] for s in slices])
    n         = len(slices)
    local_vol = build_local_vol(slices, K_grid)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor='#0f0f1a')

    # heatmap
    ax    = axes[0]
    lv_pct = local_vol.T * 100
    lv_pct[lv_pct > 80] = np.nan
    lv_pct[lv_pct < 2]  = np.nan
    KK, TT = np.meshgrid(K_grid, T_vals)
    im = ax.contourf(KK, TT, lv_pct, levels=30, cmap='RdYlGn_r')
    cb = plt.colorbar(im, ax=ax)
    cb.set_label('Local Vol (%)', color='#ccccdd')
    cb.ax.yaxis.set_tick_params(color='#ccccdd')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#ccccdd')
    ax.axvline(S, color='white', lw=1.2, ls='--', alpha=0.7,
               label=f'ATM  S={S:.0f}')
    ax.set_xlabel('Strike  K')
    ax.set_ylabel('Time to Expiry (years)')
    ax.set_title('Local Volatility Surface — Dupire Formula')
    ax.legend(fontsize=8)
    ax.grid(True)

    # slices
    ax    = axes[1]
    cols2 = cm.plasma(np.linspace(0.1, 0.9, n))
    for j, s in enumerate(slices):
        lv   = local_vol[:, j] * 100
        mask = ~np.isnan(lv) & (lv > 2) & (lv < 80)
        if mask.sum() > 3:
            ax.plot(K_grid[mask], lv[mask], color=cols2[j],
                    lw=1.8, label=s['label'])
    ax.axvline(S, color='white', lw=1, ls='--', alpha=0.4)
    ax.set_xlabel('Strike  K')
    ax.set_ylabel('Local Vol (%)')
    ax.set_title('Local Vol Slices at Each Maturity')
    ax.legend(fontsize=7, ncol=2, framealpha=0.2)
    ax.grid(True)

    fig.suptitle('Dupire Local Volatility Surface — SPX', fontsize=13,
                 color='white')
    plt.tight_layout()
    plt.savefig(outpath, dpi=150, bbox_inches='tight', facecolor='#0f0f1a')
    plt.close()
    print(f"  Saved: {outpath}")


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    print('=' * 65)
    print('Advanced Equity Derivatives HW2 — SPX SVI Local Vol')
    print('=' * 65)

    print('\nStep 1: Calibrating SVI slices...')
    slices = fit_all_slices(verbose=True)

    if len(slices) < 3:
        print('\nERROR: Need at least 3 slices.')
        print('Check that CSV files are in the data/ folder.')
        print('On your laptop rename files from "spx_quotedata (N).csv"')
        print('to "spx_quotedata__N_.csv" or update SLICE_CONFIG in svi_core.py')
        return

    print(f'\n{len(slices)} slices calibrated successfully.')
    print('\nStep 2: Generating plots...')

    plot_svi_fits(slices,  os.path.join(OUTPUT, 'svi_fit.png'))
    plot_iv_surface(slices, os.path.join(OUTPUT, 'svi_surface.png'))

    print('\nCalendar spread check:')
    plot_arbitrage(slices, os.path.join(OUTPUT, 'arbitrage_check.png'))
    plot_local_vol(slices, os.path.join(OUTPUT, 'local_vol.png'))

    # ── summary table ──
    print('\n' + '='*70)
    print('FITTED SVI PARAMETERS')
    print('='*70)
    print(f"{'Slice':<8} {'T':>6} {'q%':>5} {'a':>9} {'b':>7} "
          f"{'rho':>7} {'m':>9} {'σ':>7} {'RMSE':>9}")
    print('-'*70)
    for s in slices:
        a, b, rho, m, sig = s['params']
        print(f"{s['label']:<8} {s['T']:>6.3f} {s['q']*100:>5.2f} "
              f"{a:>9.5f} {b:>7.4f} {rho:>7.4f} {m:>9.5f} "
              f"{sig:>7.4f} {s['rmse']:>8.1f}bps")

    print(f'\nAll plots saved to: {OUTPUT}')


if __name__ == '__main__':
    main()
