"""
server.py — SPX Vol Surface Live Dashboard
Apple-style UI, historical snapshots, expiry dropdown
"""

from flask import Flask, jsonify, render_template_string
from flask_cors import CORS
import numpy as np
import pandas as pd
import threading, time, os, sqlite3, traceback
from datetime import datetime, date
from scipy.optimize import minimize
from scipy.interpolate import CubicSpline

import os as _os
try:
    import config
    USERNAME = config.USERNAME
    PASSWORD = config.PASSWORD
except ImportError:
    USERNAME = _os.environ.get('USERNAME', '')
    PASSWORD = _os.environ.get('PASSWORD', '')
    if not USERNAME or not PASSWORD:
        raise RuntimeError("Set USERNAME and PASSWORD env vars")

REFRESH_SECONDS  = 300
R                = 0.0525
MIN_DTE          = 7
MAX_DTE          = 400
MAX_SPREAD_RATIO = 0.5
MIN_STRIKES      = 6
DB_PATH          = 'surface_history.db'

app = Flask(__name__)
CORS(app)

state = {
    'timestamp': None, 'spot': None,
    'slices': [], 'alerts': [],
    'status': 'Initializing...', 'error': None,
}
state_lock = threading.Lock()

def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL, spot REAL, expiry TEXT,
            dte INTEGER, T REAL, atm_iv REAL, skew REAL,
            rmse REAL, bf_ok INTEGER,
            a REAL, b REAL, rho REAL, m REAL, sigma REAL
        )
    """)
    con.commit(); con.close()

def save_to_db(slices, spot, ts):
    con = sqlite3.connect(DB_PATH)
    for s in slices:
        p = s['params']
        con.execute("""INSERT INTO snapshots
            (ts,spot,expiry,dte,T,atm_iv,skew,rmse,bf_ok,a,b,rho,m,sigma)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (ts,spot,s['expiry'],s['dte'],s['T'],s['atm_iv'],s['skew'],
             s['rmse'],1 if s['bf_ok'] else 0,p[0],p[1],p[2],p[3],p[4]))
    con.commit(); con.close()

def get_history(expiry, limit=200):
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("""SELECT ts,spot,atm_iv,skew,rmse,bf_ok,b,rho
        FROM snapshots WHERE expiry=? ORDER BY ts DESC LIMIT ?""",
        (expiry,limit)).fetchall()
    con.close()
    rows = list(reversed(rows))
    return [dict(ts=r[0],spot=r[1],atm_iv=r[2],skew=r[3],
                 rmse=r[4],bf_ok=bool(r[5]),b=r[6],rho=r[7]) for r in rows]

def get_all_expiries():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("SELECT DISTINCT expiry FROM snapshots ORDER BY expiry").fetchall()
    con.close()
    return [r[0] for r in rows]

def load_last_snapshot():
    """Load most recent DB snapshot to show when market is closed."""
    con = sqlite3.connect(DB_PATH)
    row = con.execute("SELECT MAX(ts) FROM snapshots").fetchone()
    if not row or not row[0]:
        con.close()
        return None, None, [], []
    latest_ts = row[0]
    spot_row = con.execute("SELECT spot FROM snapshots WHERE ts=? LIMIT 1", (latest_ts,)).fetchone()
    spot = spot_row[0] if spot_row else None
    rows = con.execute("""SELECT expiry,dte,T,atm_iv,skew,rmse,bf_ok,a,b,rho,m,sigma
        FROM snapshots WHERE ts=? ORDER BY expiry""", (latest_ts,)).fetchall()
    con.close()
    k_plot = np.linspace(-0.55,0.25,150).tolist()
    slices = []
    for r in rows:
        expiry,dte,T,atm_iv,skew,rmse,bf_ok,a,b,rho,m,sigma = r
        params = [a,b,rho,m,sigma]
        k_arr = np.array(k_plot)
        iv_curve = (np.sqrt(np.maximum(svi(k_arr,a,b,rho,m,sigma),0)/T)*100).tolist()
        slices.append(dict(expiry=expiry,dte=dte,T=round(T,4),
            F=round(spot*np.exp(R*T),2) if spot else 0,
            q=round(2.0,3),atm_iv=round(atm_iv,3),skew=round(skew,3),
            rmse=round(rmse,1),bf_ok=bool(bf_ok),g_min=0.1,
            params=[round(x,5) for x in params],
            k_plot=k_plot,iv_curve=iv_curve,market_ks=[],market_ivs=[]))
    alerts=[{'level':'ok',
        'title':'Showing Last Known Surface — Market Closed',
        'plain':(f"Live data unavailable (market closed). Showing last snapshot from {latest_ts}. "
                 f"Updates automatically at 9:30am ET on trading days.")}]
    return latest_ts, spot, slices, alerts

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

def get_tastytrade_data():
    from tastytrade import Session
    from tastytrade.instruments import NestedOptionChain
    session = Session(USERNAME, PASSWORD)
    try:
        from tastytrade.market_data import get_market_data
        mdata = get_market_data(session, ['SPX'])
        spx = mdata.get('SPX')
        S = float(spx.last or ((float(spx.bid or 0)+float(spx.ask or 0))/2)) if spx else None
    except:
        S = None
    chain = NestedOptionChain.get_chain(session, 'SPX')
    records = []; today = date.today()
    for exp in chain.expirations:
        dte = (exp.expiration_date - today).days
        if dte < MIN_DTE or dte > MAX_DTE: continue
        if exp.expiration_type not in ('Regular','Monthly'): continue
        for sk in exp.strikes:
            K = float(sk.strike_price)
            rec = {'expiry':exp.expiration_date.strftime('%Y-%m-%d'),
                   'dte':dte,'strike':K,
                   'call_bid':None,'call_ask':None,'call_iv':None,
                   'put_bid':None,'put_ask':None,'put_iv':None}
            if sk.call:
                q=sk.call
                rec['call_bid']=float(q.bid) if q.bid else None
                rec['call_ask']=float(q.ask) if q.ask else None
                rec['call_iv']=float(q.implied_volatility) if q.implied_volatility else None
            if sk.put:
                q=sk.put
                rec['put_bid']=float(q.bid) if q.bid else None
                rec['put_ask']=float(q.ask) if q.ask else None
                rec['put_iv']=float(q.implied_volatility) if q.implied_volatility else None
            records.append(rec)
    return S, pd.DataFrame(records)

def process_surface(S, df):
    k_plot=np.linspace(-0.55,0.25,150); k_check=np.linspace(-0.55,0.25,300)
    slices=[]
    for expiry_str in sorted(df['expiry'].unique()):
        sub=df[df['expiry']==expiry_str].copy()
        dte=int(sub['dte'].iloc[0]); T=dte/365.0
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
        q=float(np.clip(R-np.log(F/S)/T,0,0.05)); F=S*np.exp((R-q)*T)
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
        iv_curve=(svi_iv(k_plot,T,params)*100).tolist()
        g=butterfly_g(k_check,params)
        bf_ok=bool(np.all(g>=-1e-6)); g_min=float(g.min())
        rmse=float(np.sqrt(np.mean((svi_iv(ks,T,params)-ivs)**2))*10000)
        atm_iv=float(svi_iv(0.0,T,params)*100)
        skew=float((svi_iv(-0.1,T,params)-svi_iv(0.1,T,params))*100)
        slices.append(dict(expiry=expiry_str,dte=dte,T=round(T,4),F=round(F,2),
            q=round(q*100,3),atm_iv=round(atm_iv,3),skew=round(skew,3),
            rmse=round(rmse,1),bf_ok=bf_ok,g_min=round(g_min,4),
            params=[round(x,5) for x in params.tolist()],
            k_plot=k_plot.tolist(),iv_curve=iv_curve,
            market_ks=ks.tolist(),market_ivs=(ivs*100).tolist()))
    cal_violations=[]
    for i in range(len(slices)-1):
        s1,s2=slices[i],slices[i+1]
        w1=svi(np.array(k_check),*s1['params']); w2=svi(np.array(k_check),*s2['params'])
        if np.any(w2<w1-1e-6):
            cal_violations.append({'pair':f"{s1['expiry']} vs {s2['expiry']}",
                                   'cross':round(float(np.max(w1-w2)),5)})
    alerts=[]
    for s in slices:
        if not s['bf_ok']:
            alerts.append({'level':'danger','title':f"Butterfly Arbitrage — {s['expiry']}",
                'plain':(f"The {s['expiry']} slice implies negative probability at some strikes. "
                         f"A butterfly spread there can be bought for free. g(k) min: {s['g_min']:.4f}")})
    for v in cal_violations:
        alerts.append({'level':'warning','title':f"Calendar Spread Arbitrage — {v['pair']}",
            'plain':(f"A shorter-dated option is more expensive than a longer-dated one at the "
                     f"same strike between {v['pair']}. Risk-free profit available.")})
    if not alerts:
        alerts.append({'level':'ok','title':'Surface Clean — No Arbitrage Detected',
            'plain':'All slices pass butterfly and calendar spread checks. No mispricings found.'})
    return slices, alerts

def refresh_loop():
    # On startup, immediately load last snapshot so dashboard is never blank
    try:
        ts, spot, slices, alerts = load_last_snapshot()
        if slices:
            with state_lock:
                state['timestamp']=ts; state['spot']=spot
                state['slices']=slices; state['alerts']=alerts
                state['status']='Last snapshot loaded'
            print(f"Loaded last snapshot: {ts}, {len(slices)} slices")
    except Exception as e:
        print(f"Could not load last snapshot: {e}")

    while True:
        try:
            with state_lock: state['status']='Fetching live SPX options...'; state['error']=None
            # Timeout the entire data fetch at 60 seconds
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                future = ex.submit(get_tastytrade_data)
                try:
                    S, df = future.result(timeout=60)
                except concurrent.futures.TimeoutError:
                    raise RuntimeError("Tastytrade API timeout — market may be closed")
            if df is None or len(df) == 0:
                raise RuntimeError("No option data returned — market closed or after hours")
            with state_lock: state['status']='Calibrating SVI...'
            slices, alerts = process_surface(S, df)
            if not slices:
                raise RuntimeError("No slices fitted — insufficient liquid quotes")
            ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            save_to_db(slices, S, ts)
            with state_lock:
                state['timestamp']=ts; state['spot']=round(S,2) if S else None
                state['slices']=slices; state['alerts']=alerts; state['status']='Live'
            print(f"[{ts}] Updated: {len(slices)} slices")
        except Exception as e:
            print(f"Live fetch failed: {e}")
            # Fall back to last DB snapshot so dashboard stays populated
            try:
                ts, spot, slices, alerts = load_last_snapshot()
                if slices:
                    with state_lock:
                        state['timestamp']=ts; state['spot']=spot
                        state['slices']=slices; state['alerts']=alerts
                        state['status']=f'Market closed — last snapshot: {ts}'
                        state['error']=None
            except Exception as e2:
                with state_lock:
                    state['status']='No data available'; state['error']=str(e)
        time.sleep(REFRESH_SECONDS)

@app.route('/api/surface')
def api_surface():
    with state_lock:
        return jsonify({'timestamp':state['timestamp'],'spot':state['spot'],
            'slices':state['slices'],'alerts':state['alerts'],
            'status':state['status'],'error':state['error']})

@app.route('/api/history/<expiry>')
def api_history(expiry):
    return jsonify(get_history(expiry))

@app.route('/api/expiries')
def api_expiries():
    return jsonify(get_all_expiries())

@app.route('/')
def dashboard():
    return render_template_string(open('dashboard.html').read())

init_db()

# Load last snapshot immediately before starting background thread
# This ensures dashboard is never blank even if API hangs
try:
    ts, spot, slices, alerts = load_last_snapshot()
    if slices:
        state['timestamp'] = ts
        state['spot'] = spot
        state['slices'] = slices
        state['alerts'] = alerts
        state['status'] = f'Last snapshot — market closed'
        print(f"Pre-loaded snapshot: {ts}, {len(slices)} slices")
except Exception as e:
    print(f"Could not pre-load: {e}")

if __name__ == '__main__':
    t = threading.Thread(target=refresh_loop, daemon=True)
    t.start()
    print("\nSPX Vol Surface Dashboard — http://localhost:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False)