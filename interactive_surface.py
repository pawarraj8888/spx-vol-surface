"""
interactive_surface.py
SPX Implied Vol + Local Vol — interactive 3D visualization

Saves a single self-contained HTML file (~5MB).
Open in any browser — no Python or internet connection needed.

Run:  python interactive_surface.py
"""

import numpy as np
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from svi_core import (
    S, r, fit_all_slices, svi, svi_to_iv,
    butterfly_g, build_local_vol
)

import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
os.makedirs(OUTPUT, exist_ok=True)

PALETTE = [
    '#e63946','#f4a261','#2a9d8f','#457b9d','#6a4c93',
    '#f77f00','#4cc9f0','#b5179e','#80b918'
]

BG      = '#0f0f1a'
PANEL   = '#12121f'
GRID    = '#1e1e30'
TEXT    = '#c8c8dd'


def make_interactive_html(slices, outpath):
    T_arr  = np.array([s['T'] for s in slices])
    labels = [s['label'] for s in slices]
    n      = len(slices)

    # ── grids ──
    k_fine = np.linspace(-0.55, 0.25, 200)
    K_grid = np.linspace(S * 0.68, S * 1.32, 120)

    # implied vol surface matrix  (n_T × n_k)
    IV_mat = np.array([
        svi_to_iv(k_fine, s['T'], s['params']) * 100
        for s in slices
    ])

    # local vol surface  (n_K × n_T)  → transpose to (n_T × n_K)
    lv_raw = build_local_vol(slices, K_grid)
    LV_mat = lv_raw.T * 100
    LV_mat[LV_mat > 80] = np.nan
    LV_mat[LV_mat < 2]  = np.nan

    # ATM vols
    atm_iv = [svi_to_iv(0.0, s['T'], s['params']) * 100 for s in slices]
    atm_lv = [float(LV_mat[j, np.argmin(np.abs(K_grid - s['F']))])
               if not np.all(np.isnan(LV_mat[j])) else np.nan
               for j, s in enumerate(slices)]

    # ── 4-panel figure ──
    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{'type': 'surface'}, {'type': 'surface'}],
            [{'type': 'xy'},      {'type': 'xy'}],
        ],
        subplot_titles=[
            'Implied Volatility Surface (SVI)',
            'Local Volatility Surface (Dupire)',
            'IV Smile — per maturity slice',
            'ATM Term Structure',
        ],
        vertical_spacing=0.10,
        horizontal_spacing=0.06,
    )

    # ── panel 1: IV surface ──
    fig.add_trace(go.Surface(
        x=k_fine, y=T_arr, z=IV_mat,
        colorscale='RdYlGn_r',
        colorbar=dict(x=0.44, len=0.46, thickness=12,
                      title=dict(text='IV %', font=dict(color=TEXT)),
                      tickfont=dict(color=TEXT)),
        hovertemplate='k=%{x:.3f}<br>T=%{y:.3f}y<br>IV=%{z:.2f}%<extra>Impl Vol</extra>',
        name='Implied Vol',
        showlegend=False,
    ), row=1, col=1)

    # ── panel 2: local vol surface ──
    fig.add_trace(go.Surface(
        x=K_grid, y=T_arr, z=LV_mat,
        colorscale='RdYlGn_r',
        colorbar=dict(x=1.02, len=0.46, thickness=12,
                      title=dict(text='LV %', font=dict(color=TEXT)),
                      tickfont=dict(color=TEXT)),
        hovertemplate='K=%{x:.0f}<br>T=%{y:.3f}y<br>LV=%{z:.2f}%<extra>Local Vol</extra>',
        name='Local Vol',
        showlegend=False,
    ), row=1, col=2)

    # ── panel 3: IV smile slices ──
    for j, s in enumerate(slices):
        col = PALETTE[j % len(PALETTE)]
        # market dots
        fig.add_trace(go.Scatter(
            x=s['ks'], y=s['ivs'] * 100,
            mode='markers',
            marker=dict(size=4, color=col, opacity=0.7),
            name=s['label'],
            legendgroup=s['label'],
            showlegend=True,
            hovertemplate=(f"<b>{s['label']}</b><br>"
                           "k=%{x:.3f}<br>IV=%{y:.2f}%<extra></extra>"),
        ), row=2, col=1)
        # SVI fit line
        fig.add_trace(go.Scatter(
            x=k_fine,
            y=svi_to_iv(k_fine, s['T'], s['params']) * 100,
            mode='lines',
            line=dict(color=col, width=1.8),
            name=s['label'] + ' fit',
            legendgroup=s['label'],
            showlegend=False,
            hovertemplate=(f"<b>{s['label']} SVI</b><br>"
                           "k=%{x:.3f}<br>IV=%{y:.2f}%<extra></extra>"),
        ), row=2, col=1)

    # ── panel 4: ATM term structure ──
    fig.add_trace(go.Scatter(
        x=T_arr, y=atm_iv,
        mode='lines+markers+text',
        text=labels, textposition='top center',
        textfont=dict(size=9, color=TEXT),
        line=dict(color='#4cc9f0', width=2.5),
        marker=dict(size=9, color='#4cc9f0',
                    line=dict(color='white', width=1)),
        name='ATM Implied Vol',
        hovertemplate='T=%{x:.3f}y<br>ATM IV=%{y:.2f}%<extra></extra>',
    ), row=2, col=2)

    fig.add_trace(go.Scatter(
        x=T_arr, y=atm_lv,
        mode='lines+markers',
        line=dict(color='#e63946', width=2.5, dash='dash'),
        marker=dict(size=9, color='#e63946',
                    line=dict(color='white', width=1)),
        name='ATM Local Vol',
        hovertemplate='T=%{x:.3f}y<br>ATM LV=%{y:.2f}%<extra></extra>',
    ), row=2, col=2)

    # ── 3D scene styling ──
    scene_common = dict(
        bgcolor=PANEL,
        xaxis=dict(backgroundcolor=PANEL, gridcolor=GRID,
                   tickfont=dict(color=TEXT), title=dict(text='', font=dict(color=TEXT))),
        yaxis=dict(backgroundcolor=PANEL, gridcolor=GRID,
                   tickfont=dict(color=TEXT), title=dict(text='', font=dict(color=TEXT))),
        zaxis=dict(backgroundcolor=PANEL, gridcolor=GRID,
                   tickfont=dict(color=TEXT), title=dict(text='', font=dict(color=TEXT))),
        camera=dict(eye=dict(x=1.6, y=-1.9, z=0.85)),
    )
    fig.update_layout(
        scene  = dict(**scene_common,
                      xaxis_title='Log-moneyness k',
                      yaxis_title='Maturity T (y)',
                      zaxis_title='IV (%)'),
        scene2 = dict(**scene_common,
                      xaxis_title='Strike K',
                      yaxis_title='Maturity T (y)',
                      zaxis_title='Local Vol (%)'),
    )

    # ── 2D axes ──
    axis_style = dict(gridcolor=GRID, zerolinecolor='#333355',
                      tickfont=dict(color=TEXT),
                      title=dict(text='', font=dict(color=TEXT)))
    fig.update_xaxes(**axis_style, row=2, col=1)
    fig.update_yaxes(**axis_style, row=2, col=1)
    fig.update_xaxes(**axis_style, row=2, col=2)
    fig.update_yaxes(**axis_style, row=2, col=2)

    fig.update_xaxes(title_text='Log-moneyness  k = log(K/F)', row=2, col=1)
    fig.update_yaxes(title_text='Implied Vol (%)',              row=2, col=1)
    fig.update_xaxes(title_text='Time to Expiry (years)',       row=2, col=2)
    fig.update_yaxes(title_text='Vol (%)',                      row=2, col=2)

    # ── add zero-line on smile panel ──
    

    # ── overall layout ──
    fig.update_layout(
        title=dict(
            text=(
                '<b>SPX Volatility Surface — SVI Calibration & Dupire Local Vol</b>'
                f'<br><sup>CBOE Delayed Quotes, 20 April 2026  |  '
                f'Spot S = {S:.0f}  |  r = {r:.2%}  |  q ≈ 2.0%  |  '
                '9 Monthly Expirations May 2026 – Jan 2027</sup>'
            ),
            font=dict(size=16, color='white'),
            x=0.5, xanchor='center',
        ),
        height=950,
        paper_bgcolor=BG,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT, family='monospace', size=11),
        legend=dict(
            bgcolor='rgba(18,18,31,0.85)',
            bordercolor='#333355',
            borderwidth=1,
            font=dict(size=10, color=TEXT),
            x=1.05, y=0.25,
        ),
        margin=dict(t=100, b=40, l=40, r=120),

        # subtitle annotations
        annotations=[
            dict(text='<b>Implied Volatility Surface (SVI)</b>',
                 x=0.225, y=0.985, xref='paper', yref='paper',
                 showarrow=False, font=dict(size=12, color=TEXT)),
            dict(text='<b>Local Volatility Surface (Dupire)</b>',
                 x=0.775, y=0.985, xref='paper', yref='paper',
                 showarrow=False, font=dict(size=12, color=TEXT)),
            dict(text='<b>IV Smile — per maturity slice</b>',
                 x=0.225, y=0.46, xref='paper', yref='paper',
                 showarrow=False, font=dict(size=12, color=TEXT)),
            dict(text='<b>ATM Term Structure</b>',
                 x=0.775, y=0.46, xref='paper', yref='paper',
                 showarrow=False, font=dict(size=12, color=TEXT)),
        ],
    )

    fig.write_html(
        outpath,
        include_plotlyjs='cdn',
        full_html=True,
        config={
            'displayModeBar': True,
            'scrollZoom': True,
            'toImageButtonOptions': {
                'format': 'png', 'filename': 'spx_vol_surface',
                'height': 950, 'width': 1600, 'scale': 2
            },
        },
    )
    print(f"  Saved: {outpath}")


def main():
    print('=' * 65)
    print('SPX Interactive Vol Surface')
    print('=' * 65)

    print('\nCalibrating SVI slices...')
    slices = fit_all_slices(verbose=True)

    if len(slices) < 3:
        print('\nNeed at least 3 slices — check data/ folder.')
        return

    print(f'\n{len(slices)} slices ready. Building interactive HTML...')
    make_interactive_html(
        slices,
        os.path.join(OUTPUT, 'vol_surface_interactive.html')
    )
    print('\nDone — open outputs/vol_surface_interactive.html in your browser.')


if __name__ == '__main__':
    main()
