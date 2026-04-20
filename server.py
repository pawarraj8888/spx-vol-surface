"""
server.py
Live SPX Vol Surface Dashboard — Backend

Runs a Flask server that:
  1. Pulls live SPX data from Tastytrade every 5 minutes
  2. Fits SVI surface
  3. Serves latest surface as JSON at /api/surface
  4. Serves the dashboard HTML at /

Run:
  python server.py

Then open: http://localhost:5000
"""

from flask import Flask, jsonify, render_template_string
import numpy as np
import pandas as pd
import threading, time, os, traceback
from datetime import datetime, date
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline

# ── credentials ───────────────────────────────────────────────
import os
try:
    import config
    USERNAME = config.USERNAME
    PASSWORD = config.PASSWORD
except ImportError:
    USERNAME = os.environ.get('USERNAME', '')
    PASSWORD = os.environ.get('PASSWORD', '')
    if not USERNAME or not PASSWORD:
        raise RuntimeError("No credentials found — set USERNAME and PASSWORD environment variables")

# ── settings ──────────────────────────────────────────────────
REFRESH_SECONDS  = 300   # 5 minutes
R                = 0.0525
MIN_DTE          = 7
MAX_DTE          = 400
MAX_SPREAD_RATIO = 0.5
MIN_STRIKES      = 6

app = Flask(__name__)

# shared state — updated by background thread
state = {
    'timestamp'      : None,
    'spot'           : None,
    'slices'         : [],
    'alerts'         : [],
    'cal_violations' : [],
    'status'         : 'Initializing...',
    'error'          : None,
}
state_lock = threading.Lock()


# ══════════════════════════════════════════════════════════════
# SVI MATH
# ══════════════════════════════════════════════════════════════

def svi(k, a, b, rho, m, sigma):
    return a + b*(rho*(k-m)+np.sqrt((k-m)**2+sigma**2))

def svi_iv(k, T, p):
    return np.sqrt(np.maximum(svi(k,*p),0)/T)

def fit_svi(ks, ws):
    best, bl = None, np.inf
    np.random.seed(42)
    for _ in range(50):
        a0=np.random.uniform(1e-6,max(np.percentile(ws,10),1e-4))
        b0=np.random.uniform(0.02,0.4); r0=np.random.uniform(-0.98,-0.05)
        m0=np.random.uniform(ks.min(),ks.max()); s0=np.random.uniform(0.05,0.6)
        def obj(p):
            a,b,rho,m,s=p
            if b<=0 or abs(rho)>=1 or s<=0: return 1e10
            if a+b*s*np.sqrt(1-rho**2)<-1e-9: return 1e10
            w=svi(ks,a,b,rho,m,s)
            if np.any(w<=0): return 1e10
            return float(np.sum((w-ws)**2))
        bounds=[(1e-9,1),(1e-4,2),(-0.999,-0.001),(-2,1),(1e-4,2)]
        try:
            res=minimize(obj,[a0,b0,r0,m0,s0],method='L-BFGS-B',bounds=bounds,
                         options={'maxiter':3000,'ftol':1e-14})
            if res.success and res.fun<bl: bl,best=res.fun,res.x
        except: pass
    return best

def butterfly_g(k_grid, params):
    dk=1e-5
    w0=svi(k_grid,*params); wp=svi(k_grid+dk,*params); wm=svi(k_grid-dk,*params)
    w1=(wp-wm)/(2*dk); w2=(wp-2*w0+wm)/dk**2
    return (1-k_grid*w1/(2*w0))**2-w1**2/4*(1/w0+0.25)+w2/2


# ══════════════════════════════════════════════════════════════
# DATA PIPELINE
# ══════════════════════════════════════════════════════════════

def get_tastytrade_data():
    """Pull live SPX chain and spot from Tastytrade."""
    from tastytrade import Session
    from tastytrade.instruments import NestedOptionChain

    session = Session(USERNAME, PASSWORD)

    # get spot
    from tastytrade.market_data import get_market_data
    mdata = get_market_data(session, ['SPX'])
    spx   = mdata.get('SPX')
    if spx:
        S = float(spx.last or ((float(spx.bid or 0)+float(spx.ask or 0))/2))
    else:
        S = None

    # get chain
    chain   = NestedOptionChain.get_chain(session, 'SPX')
    records = []
    today   = date.today()

    for exp in chain.expirations:
        dte = (exp.expiration_date - today).days
        if dte < MIN_DTE or dte > MAX_DTE: continue
        if exp.expiration_type not in ('Regular', 'Monthly'): continue

        for sk in exp.strikes:
            K   = float(sk.strike_price)
            rec = {'expiry': exp.expiration_date.strftime('%Y-%m-%d'),
                   'dte': dte, 'strike': K,
                   'call_bid':None,'call_ask':None,'call_iv':None,
                   'put_bid':None,'put_ask':None,'put_iv':None}
            if sk.call:
                q=sk.call
                rec['call_bid']=float(q.bid) if q.bid else None
                rec['call_ask']=float(q.ask) if q.ask else None
                rec['call_iv'] =float(q.implied_volatility) if q.implied_volatility else None
            if sk.put:
                q=sk.put
                rec['put_bid']=float(q.bid) if q.bid else None
                rec['put_ask']=float(q.ask) if q.ask else None
                rec['put_iv'] =float(q.implied_volatility) if q.implied_volatility else None
            records.append(rec)

    return S, pd.DataFrame(records)


def process_surface(S, df):
    """Fit SVI to all slices, run arbitrage checks, return structured data."""
    k_plot  = np.linspace(-0.55, 0.25, 150)
    k_check = np.linspace(-0.55, 0.25, 300)
    slices  = []

    for expiry_str in sorted(df['expiry'].unique()):
        sub = df[df['expiry']==expiry_str].copy()
        dte = int(sub['dte'].iloc[0])
        T   = dte/365.0

        # forward
        sub['dist']=(sub['strike']-S).abs(); sub=sub.sort_values('dist')
        Fs=[]
        for _,row in sub.head(10).iterrows():
            K=row['strike']
            C=((row['call_bid'] or 0)+(row['call_ask'] or 0))/2
            P=((row['put_bid']  or 0)+(row['put_ask']  or 0))/2
            if C>0 and P>0:
                F=(C-P)*np.exp(R*T)+K
                if 0.7*S<F<1.3*S: Fs.append(F)
        F=float(np.median(Fs)) if Fs else S*np.exp(R*T)
        q=float(np.clip(R-np.log(F/S)/T,0,0.05))
        F=S*np.exp((R-q)*T)

        # OTM filter
        recs=[]
        for _,row in sub.iterrows():
            K=row['strike']
            if K<=F: bid,ask,iv=row['put_bid'],row['put_ask'],row['put_iv']
            else:    bid,ask,iv=row['call_bid'],row['call_ask'],row['call_iv']
            if any(x is None for x in [bid,ask,iv]): continue
            if iv<=0.01 or iv>=3 or bid<=0: continue
            mid=(bid+ask)/2
            if mid>0 and (ask-bid)/mid>MAX_SPREAD_RATIO: continue
            recs.append({'strike':float(K),'iv':float(iv)})
        if len(recs)<MIN_STRIKES: continue

        res=pd.DataFrame(recs).sort_values('strike').drop_duplicates('strike')
        Ks=res['strike'].values; ivs=res['iv'].values
        ks=np.log(Ks/F); ws=ivs**2*T
        params=fit_svi(ks,ws)
        if params is None: continue

        # smile curve for plotting
        iv_curve = (svi_iv(k_plot, T, params)*100).tolist()

        # butterfly check
        g      = butterfly_g(k_check, params)
        bf_ok  = bool(np.all(g>=-1e-6))
        g_min  = float(g.min())

        # metrics
        rmse   = float(np.sqrt(np.mean((svi_iv(ks,T,params)-ivs)**2))*10000)
        atm_iv = float(svi_iv(0.0,T,params)*100)
        skew   = float((svi_iv(-0.1,T,params)-svi_iv(0.1,T,params))*100)

        slices.append(dict(
            expiry=expiry_str, dte=dte, T=round(T,4),
            F=round(F,2), q=round(q*100,3),
            atm_iv=round(atm_iv,3), skew=round(skew,3),
            rmse=round(rmse,1),
            bf_ok=bf_ok, g_min=round(g_min,4),
            params=[round(x,5) for x in params.tolist()],
            k_plot=k_plot.tolist(),
            iv_curve=iv_curve,
            market_ks=ks.tolist(),
            market_ivs=(ivs*100).tolist(),
        ))

    # calendar spread check
    cal_violations=[]
    for i in range(len(slices)-1):
        s1,s2=slices[i],slices[i+1]
        w1=svi(np.array(k_check),*s1['params'])
        w2=svi(np.array(k_check),*s2['params'])
        if np.any(w2<w1-1e-6):
            cal_violations.append({
                'pair' : f"{s1['expiry']} vs {s2['expiry']}",
                'cross': round(float(np.max(w1-w2)),5),
            })

    # human-readable alerts
    alerts=[]
    for s in slices:
        if not s['bf_ok']:
            alerts.append({
                'level'  : 'danger',
                'title'  : f"Butterfly Arbitrage — {s['expiry']}",
                'plain'  : (f"The {s['expiry']} expiry has a problem: the implied "
                            f"probability distribution goes negative at some strike prices. "
                            f"This means someone could buy a butterfly spread for free and "
                            f"make guaranteed money. The g(k) function hit {s['g_min']:.4f} "
                            f"(must stay above 0). This slice needs to be refit or excluded."),
            })
    for v in cal_violations:
        alerts.append({
            'level' : 'warning',
            'title' : f"Calendar Spread Arbitrage — {v['pair']}",
            'plain' : (f"The {v['pair']} slices are crossing: a shorter-dated option "
                       f"is more expensive than a longer-dated one at some strikes. "
                       f"This is a free lunch — buy the cheap one, sell the expensive one. "
                       f"Maximum crossing amount: {v['cross']:.5f} total variance units. "
                       f"This usually happens around sudden vol spikes or events."),
        })
    if not alerts:
        alerts.append({
            'level' : 'ok',
            'title' : 'No Arbitrage Detected',
            'plain' : ('All slices pass butterfly and calendar spread checks. '
                       'The surface is clean and consistent. No free money available.'),
        })

    return slices, alerts, cal_violations


# ══════════════════════════════════════════════════════════════
# BACKGROUND THREAD
# ══════════════════════════════════════════════════════════════

def refresh_loop():
    while True:
        try:
            with state_lock:
                state['status'] = 'Fetching live data from Tastytrade...'
                state['error']  = None

            S, df = get_tastytrade_data()

            with state_lock:
                state['status'] = f'Fitting SVI to {df["expiry"].nunique()} expiries...'

            slices, alerts, cal_v = process_surface(S, df)

            with state_lock:
                state['timestamp']      = datetime.now().strftime('%Y-%m-%d %H:%M:%S ET')
                state['spot']           = round(S, 2) if S else None
                state['slices']         = slices
                state['alerts']         = alerts
                state['cal_violations'] = cal_v
                state['status']         = 'Live'

            print(f"[{state['timestamp']}] Updated: {len(slices)} slices, "
                  f"{len(alerts)} alerts")

        except Exception as e:
            with state_lock:
                state['status'] = 'Error — retrying...'
                state['error']  = str(e)
            print(f"Error: {e}")
            traceback.print_exc()

        time.sleep(REFRESH_SECONDS)


# ══════════════════════════════════════════════════════════════
# API ROUTES
# ══════════════════════════════════════════════════════════════

@app.route('/api/surface')
def api_surface():
    with state_lock:
        return jsonify({
            'timestamp'      : state['timestamp'],
            'spot'           : state['spot'],
            'slices'         : state['slices'],
            'alerts'         : state['alerts'],
            'cal_violations' : state['cal_violations'],
            'status'         : state['status'],
            'error'          : state['error'],
        })


@app.route('/')
def dashboard():
    return render_template_string(DASHBOARD_HTML)


# ══════════════════════════════════════════════════════════════
# DASHBOARD HTML
# ══════════════════════════════════════════════════════════════

DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SPX Vol Surface Monitor</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.26.0/plotly.min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    --bg:       #080c14;
    --panel:    #0d1220;
    --border:   #1a2235;
    --accent:   #00e5ff;
    --green:    #00e676;
    --yellow:   #ffd740;
    --red:      #ff5252;
    --text:     #c8d8f0;
    --muted:    #4a5a7a;
    --font-hd:  'Syne', sans-serif;
    --font-mono:'DM Mono', monospace;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-mono);
    font-size: 13px;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* animated grid background */
  body::before {
    content: '';
    position: fixed; inset: 0; z-index: 0;
    background-image:
      linear-gradient(rgba(0,229,255,0.03) 1px, transparent 1px),
      linear-gradient(90deg, rgba(0,229,255,0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
  }

  .wrap { position: relative; z-index: 1; max-width: 1400px; margin: 0 auto; padding: 24px; }

  /* ── header ── */
  header {
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 28px; padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }
  .logo { font-family: var(--font-hd); font-size: 22px; font-weight: 800; letter-spacing: -0.5px; }
  .logo span { color: var(--accent); }
  .meta { display: flex; gap: 24px; align-items: center; }
  .spot-box {
    font-family: var(--font-hd); font-size: 28px; font-weight: 700;
    color: var(--accent); letter-spacing: -1px;
  }
  .spot-label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; }
  .status-pill {
    display: flex; align-items: center; gap: 6px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 20px; padding: 6px 14px; font-size: 11px;
  }
  .pulse {
    width: 7px; height: 7px; border-radius: 50%; background: var(--green);
    animation: pulse 2s infinite;
  }
  .pulse.error { background: var(--red); animation: none; }
  @keyframes pulse {
    0%,100% { opacity:1; box-shadow: 0 0 0 0 rgba(0,230,118,0.4); }
    50%      { opacity:.7; box-shadow: 0 0 0 6px rgba(0,230,118,0); }
  }
  .next-update { font-size: 10px; color: var(--muted); }

  /* ── alerts ── */
  .alerts { display: flex; flex-direction: column; gap: 10px; margin-bottom: 24px; }
  .alert {
    border-radius: 8px; padding: 14px 18px;
    border-left: 3px solid;
    background: var(--panel);
    animation: slideIn 0.4s ease;
  }
  @keyframes slideIn { from { opacity:0; transform: translateY(-8px); } to { opacity:1; transform:none; } }
  .alert.ok      { border-color: var(--green); }
  .alert.warning { border-color: var(--yellow); }
  .alert.danger  { border-color: var(--red); }
  .alert-title {
    font-family: var(--font-hd); font-weight: 700; font-size: 13px;
    margin-bottom: 6px;
  }
  .alert.ok      .alert-title { color: var(--green); }
  .alert.warning .alert-title { color: var(--yellow); }
  .alert.danger  .alert-title { color: var(--red); }
  .alert-plain { color: var(--text); line-height: 1.6; font-size: 12px; }
  .alert-tag {
    display: inline-block; font-size: 9px; font-weight: 600;
    letter-spacing: 1.5px; text-transform: uppercase;
    padding: 2px 8px; border-radius: 4px; margin-right: 8px;
    vertical-align: middle;
  }
  .alert.ok      .alert-tag { background: rgba(0,230,118,0.15); color: var(--green); }
  .alert.warning .alert-tag { background: rgba(255,215,64,0.15); color: var(--yellow); }
  .alert.danger  .alert-tag { background: rgba(255,82,82,0.15);  color: var(--red); }

  /* ── grid ── */
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 16px; }
  .grid-3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; margin-bottom: 16px; }

  /* ── panel ── */
  .panel {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 18px;
  }
  .panel-title {
    font-family: var(--font-hd); font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 1.5px;
    color: var(--muted); margin-bottom: 14px;
  }

  /* ── surface table ── */
  .surface-table { width: 100%; border-collapse: collapse; }
  .surface-table th {
    text-align: left; font-size: 9px; font-weight: 500;
    text-transform: uppercase; letter-spacing: 1px;
    color: var(--muted); padding: 6px 10px;
    border-bottom: 1px solid var(--border);
  }
  .surface-table td {
    padding: 9px 10px; font-size: 12px;
    border-bottom: 1px solid rgba(26,34,53,0.5);
  }
  .surface-table tr:hover td { background: rgba(0,229,255,0.03); }
  .badge {
    display: inline-block; font-size: 9px; font-weight: 600;
    padding: 2px 7px; border-radius: 4px; letter-spacing: 0.5px;
  }
  .badge.ok      { background: rgba(0,230,118,0.15); color: var(--green); }
  .badge.fail    { background: rgba(255,82,82,0.15);  color: var(--red); }
  .rmse-bar {
    display: inline-block; height: 4px; border-radius: 2px;
    background: var(--accent); opacity: 0.6; vertical-align: middle;
    margin-left: 6px;
  }

  /* ── charts ── */
  .chart-box { height: 300px; }
  .chart-box-tall { height: 380px; }

  /* ── atm cards ── */
  .atm-cards { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  .atm-card {
    flex: 1; min-width: 100px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 14px; text-align: center;
    cursor: pointer; transition: border-color 0.2s;
  }
  .atm-card:hover, .atm-card.active { border-color: var(--accent); }
  .atm-card .exp  { font-size: 10px; color: var(--muted); margin-bottom: 4px; }
  .atm-card .vol  { font-family: var(--font-hd); font-size: 20px; font-weight: 700; color: var(--accent); }
  .atm-card .dte  { font-size: 9px; color: var(--muted); margin-top: 2px; }
  .atm-card .skew { font-size: 10px; color: var(--yellow); margin-top: 3px; }

  /* ── tooltip ── */
  .explain-btn {
    display: inline-block; width: 16px; height: 16px; line-height: 16px;
    text-align: center; border-radius: 50%; background: var(--border);
    color: var(--muted); font-size: 10px; cursor: help;
    margin-left: 6px; vertical-align: middle;
    font-family: serif; font-style: italic;
  }
  .explain-btn:hover { background: var(--accent); color: var(--bg); }

  /* ── footer ── */
  footer {
    margin-top: 32px; padding-top: 16px;
    border-top: 1px solid var(--border);
    text-align: center; font-size: 10px; color: var(--muted);
  }
  footer a { color: var(--accent); text-decoration: none; }

  /* ── loading ── */
  .loading {
    text-align: center; padding: 60px;
    font-family: var(--font-hd); font-size: 16px; color: var(--muted);
  }
  .spinner {
    display: inline-block; width: 24px; height: 24px;
    border: 2px solid var(--border); border-top-color: var(--accent);
    border-radius: 50%; animation: spin 0.8s linear infinite;
    margin-right: 10px; vertical-align: middle;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  @media (max-width: 900px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .atm-cards { gap: 6px; }
    .atm-card .vol { font-size: 16px; }
  }
</style>
</head>
<body>
<div class="wrap">

  <!-- header -->
  <header>
    <div>
      <div class="logo">SPX <span>Vol</span> Surface</div>
      <div class="spot-label">Live Implied &amp; Local Volatility Monitor</div>
    </div>
    <div class="meta">
      <div>
        <div class="spot-label">S&amp;P 500</div>
        <div class="spot-box" id="spot">--</div>
      </div>
      <div>
        <div class="status-pill">
          <div class="pulse" id="pulse-dot"></div>
          <span id="status-text">Connecting...</span>
        </div>
        <div class="next-update" id="next-update" style="margin-top:4px;text-align:center"></div>
      </div>
    </div>
  </header>

  <!-- alerts -->
  <div class="alerts" id="alerts">
    <div class="loading"><span class="spinner"></span>Loading live surface data...</div>
  </div>

  <!-- ATM vol cards -->
  <div class="panel-title" style="margin-bottom:8px">
    ATM Implied Vol by Expiry
    <span class="explain-btn" title="ATM vol = the implied volatility of an option struck right at the current stock price. Higher = market expects bigger moves.">i</span>
  </div>
  <div class="atm-cards" id="atm-cards"></div>

  <!-- smile + term structure -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">
        Vol Smile — Selected Expiry
        <span class="explain-btn" title="Shows implied vol vs strike for one expiry. Steep left slope = puts are expensive = market fears a crash. Click an expiry above to switch.">i</span>
      </div>
      <div class="chart-box" id="smile-chart"></div>
    </div>
    <div class="panel">
      <div class="panel-title">
        ATM Vol Term Structure
        <span class="explain-btn" title="ATM vol across maturities. Upward sloping = normal. Inverted = market expects near-term stress to resolve. Humps = event pricing.">i</span>
      </div>
      <div class="chart-box" id="term-chart"></div>
    </div>
  </div>

  <!-- surface table -->
  <div class="panel" style="margin-bottom:16px">
    <div class="panel-title">
      Full Surface Parameters
      <span class="explain-btn" title="One row per expiry. b = vol-of-vol (how much vol itself moves). rho = skew (negative = puts expensive). RMSE = fit error in vol basis points. BF = butterfly arbitrage check.">i</span>
    </div>
    <div id="table-container">
      <div class="loading" style="padding:30px"><span class="spinner"></span></div>
    </div>
  </div>

  <!-- arbitrage explainer -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-title">
        What is Butterfly Arbitrage?
      </div>
      <p style="line-height:1.7;color:var(--text);font-size:12px">
        A <strong style="color:var(--accent)">butterfly spread</strong> is an options position that
        pays off if the stock ends up near a specific price. If the vol surface implies a
        <em>negative probability</em> of the stock being at some price, you could buy a butterfly
        there for free and collect guaranteed profit.<br><br>
        We check this using Gatheral's <strong style="color:var(--accent)">g(k) function</strong> —
        it must stay above zero everywhere. If it goes negative, the surface has a butterfly arbitrage.
        <br><br>
        <span style="color:var(--green)">Green = safe. </span>
        <span style="color:var(--red)">Red = free money exists.</span>
      </p>
    </div>
    <div class="panel">
      <div class="panel-title">
        What is Calendar Spread Arbitrage?
      </div>
      <p style="line-height:1.7;color:var(--text);font-size:12px">
        A <strong style="color:var(--accent)">calendar spread</strong> buys one expiry and sells another
        at the same strike. Normally, longer-dated options should be worth more because there is more
        time for the stock to move.<br><br>
        If a shorter-dated option is <em>more expensive</em> than a longer-dated one, you could buy
        the cheap one and sell the expensive one for a guaranteed profit with no risk — a
        <strong style="color:var(--accent)">free lunch</strong>.<br><br>
        We check that total implied variance is <em>non-decreasing</em> across maturities at every
        strike. A crossing of the variance curves is a violation.
        <br><br>
        <span style="color:var(--green)">No crossings = safe.</span>
        <span style="color:var(--yellow)">Crossing = free lunch exists.</span>
      </p>
    </div>
  </div>

  <footer style="margin-top:24px">
    Built by Raj Pawar &nbsp;|&nbsp;
    NYU MFE &nbsp;|&nbsp;
    <a href="https://github.com/pawarraj8888/spx-vol-surface" target="_blank">GitHub</a>
    &nbsp;|&nbsp; Data: Tastytrade API &nbsp;|&nbsp; Methodology: Gatheral SVI + Dupire Local Vol
    &nbsp;|&nbsp; Refreshes every 5 minutes during market hours
  </footer>

</div>

<script>
// ── state ──────────────────────────────────────────────────
let data        = null;
let selectedIdx = 0;
let countdown   = 300;

const PLOTLY_LAYOUT = (title, xlab, ylab) => ({
  title: { text: title, font: { family:'Syne,sans-serif', size:12, color:'#4a5a7a' } },
  paper_bgcolor:'transparent', plot_bgcolor:'transparent',
  font: { family:'DM Mono,monospace', size:11, color:'#c8d8f0' },
  xaxis: { title:{text:xlab,font:{size:10}}, gridcolor:'#1a2235', zerolinecolor:'#1a2235', color:'#4a5a7a' },
  yaxis: { title:{text:ylab,font:{size:10}}, gridcolor:'#1a2235', zerolinecolor:'#1a2235', color:'#4a5a7a' },
  margin: { t:30, b:50, l:55, r:20 },
  showlegend: true,
  legend: { font:{size:10,color:'#c8d8f0'}, bgcolor:'transparent' },
});

// ── fetch ───────────────────────────────────────────────────
async function fetchData() {
  try {
    const res = await fetch('/api/surface');
    data = await res.json();
    render();
  } catch(e) {
    document.getElementById('status-text').textContent = 'Connection error';
    document.getElementById('pulse-dot').classList.add('error');
  }
}

// ── render ──────────────────────────────────────────────────
function render() {
  if (!data) return;

  // header
  document.getElementById('spot').textContent =
    data.spot ? data.spot.toLocaleString('en-US', {minimumFractionDigits:2}) : '--';
  document.getElementById('status-text').textContent = data.status || 'Live';
  const dot = document.getElementById('pulse-dot');
  dot.classList.toggle('error', !!data.error);

  renderAlerts();
  renderATMCards();
  renderSmile();
  renderTermStructure();
  renderTable();
}

function renderAlerts() {
  const el = document.getElementById('alerts');
  if (!data.alerts || data.alerts.length === 0) { el.innerHTML=''; return; }
  el.innerHTML = data.alerts.map(a => `
    <div class="alert ${a.level}">
      <div class="alert-title">
        <span class="alert-tag">${a.level === 'ok' ? 'CLEAN' : a.level === 'warning' ? 'WARNING' : 'ALERT'}</span>
        ${a.title}
      </div>
      <div class="alert-plain">${a.plain}</div>
    </div>
  `).join('');
}

function renderATMCards() {
  const el = document.getElementById('atm-cards');
  if (!data.slices || data.slices.length === 0) { el.innerHTML=''; return; }
  el.innerHTML = data.slices.map((s,i) => `
    <div class="atm-card ${i===selectedIdx?'active':''}" onclick="selectSlice(${i})">
      <div class="exp">${s.expiry}</div>
      <div class="vol">${s.atm_iv.toFixed(1)}<span style="font-size:13px;color:#4a5a7a">%</span></div>
      <div class="dte">${s.dte}d</div>
      <div class="skew">skew ${s.skew.toFixed(1)} vpts</div>
    </div>
  `).join('');
}

function selectSlice(i) {
  selectedIdx = i;
  renderATMCards();
  renderSmile();
}

function renderSmile() {
  if (!data.slices || data.slices.length === 0) return;
  const s = data.slices[selectedIdx] || data.slices[0];
  const traces = [
    {
      x: s.k_plot, y: s.iv_curve,
      mode: 'lines', name: 'SVI fit',
      line: { color:'#00e5ff', width:2.5 },
    },
    {
      x: s.market_ks, y: s.market_ivs,
      mode: 'markers', name: 'Market OTM',
      marker: { color:'white', size:4, opacity:0.7 },
    },
  ];
  const layout = PLOTLY_LAYOUT(
    `${s.expiry} (T=${s.T}y  RMSE=${s.rmse}bps)`,
    'Log-moneyness k = log(K/F)', 'Implied Vol (%)'
  );
  Plotly.react('smile-chart', traces, layout, {responsive:true, displayModeBar:false});
}

function renderTermStructure() {
  if (!data.slices || data.slices.length === 0) return;
  const Ts   = data.slices.map(s=>s.T);
  const IVs  = data.slices.map(s=>s.atm_iv);
  const exps = data.slices.map(s=>s.expiry.slice(5));
  const traces = [{
    x: Ts, y: IVs, text: exps,
    mode: 'lines+markers+text',
    textposition: 'top center',
    textfont: { size:9, color:'#4a5a7a' },
    line: { color:'#00e5ff', width:2 },
    marker: { color:'#00e5ff', size:8 },
    name: 'ATM IV',
  }];
  Plotly.react('term-chart', traces,
    PLOTLY_LAYOUT('', 'Time to Expiry (years)', 'ATM Implied Vol (%)'),
    {responsive:true, displayModeBar:false});
}

function renderTable() {
  if (!data.slices || data.slices.length === 0) return;
  const rows = data.slices.map(s => {
    const rmseBar = Math.min(s.rmse/200*80, 80);
    const bfBadge = s.bf_ok
      ? '<span class="badge ok">PASS</span>'
      : '<span class="badge fail">FAIL</span>';
    return `
      <tr>
        <td style="color:#00e5ff">${s.expiry}</td>
        <td>${s.dte}d</td>
        <td style="color:#00e5ff">${s.atm_iv.toFixed(2)}%</td>
        <td style="color:#ffd740">${s.skew.toFixed(2)} vpts</td>
        <td>${s.params[1].toFixed(4)}</td>
        <td>${s.params[2].toFixed(4)}</td>
        <td>${s.params[4].toFixed(4)}</td>
        <td>
          ${s.rmse.toFixed(0)}bps
          <span class="rmse-bar" style="width:${rmseBar}px"></span>
        </td>
        <td>${bfBadge}</td>
      </tr>`;
  }).join('');

  document.getElementById('table-container').innerHTML = `
    <table class="surface-table">
      <thead>
        <tr>
          <th>Expiry</th><th>DTE</th>
          <th>ATM Vol <span class="explain-btn" title="Implied vol at-the-money — the market's expected move">i</span></th>
          <th>25d Skew <span class="explain-btn" title="Vol difference between 10-delta put and call wings. Bigger = steeper smile">i</span></th>
          <th>b <span class="explain-btn" title="Wing slope parameter — higher b means wings are steeper (more vol of vol)">i</span></th>
          <th>rho <span class="explain-btn" title="Skew correlation — closer to -1 means stronger left skew (puts much more expensive than calls)">i</span></th>
          <th>sigma <span class="explain-btn" title="ATM curvature — controls how rounded the smile is at the money">i</span></th>
          <th>RMSE <span class="explain-btn" title="Fit error in vol basis points. 1 bps = 0.01% vol. Lower is better.">i</span></th>
          <th>BF Check <span class="explain-btn" title="Butterfly arbitrage check. PASS = no negative densities. FAIL = free money exists.">i</span></th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>`;
}

// ── countdown timer ─────────────────────────────────────────
function tick() {
  countdown--;
  if (countdown <= 0) {
    countdown = 300;
    fetchData();
  }
  const m = Math.floor(countdown/60);
  const s = countdown%60;
  document.getElementById('next-update').textContent =
    `next update in ${m}:${String(s).padStart(2,'0')}`;
}

// ── init ────────────────────────────────────────────────────
fetchData();
setInterval(tick, 1000);
</script>
</body>
</html>"""


# ══════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # start background data refresh thread
    t = threading.Thread(target=refresh_loop, daemon=True)
    t.start()

    print("\nStarting SPX Vol Surface Dashboard")
    print("Open in browser: http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
