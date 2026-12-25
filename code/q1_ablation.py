"""Input ablation for HubGARCH, skewed-t GJR-HubGARCH and penalised HubGARCH (index level, refit every January).

Inputs, all known before session t: HUB (hub-stress index, excludes the VIX future), VIX (VIX future, squared ratio),
SPX (squared standardised S&P 500 return of the previous US session, India only), IVIX (India VIX, squared ratio to its
expanding mean, available from March 2008; set to its mean of one before that).
Same protocol as p2_index.py. Output: ../results/q1_daily_<m>.csv, q1_fits.csv
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as tdist
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G
import mdata
from g04_stress_hist import expanding_regressors
from p2_index import index_returns
OUT = mdata.ROOT / 'results'
LEV = (.01, .025, .05)
T_SPECS = {'india': {'none': [], 'VIX': ['VIX'], 'HUB': ['HUB'], 'SPX': ['SPX'], 'IVIX': ['IVIX'], 'HUB+VIX': ['HUB', 'VIX'],
                     'HUB+VIX+SPX': ['HUB', 'VIX', 'SPX'], 'HUB+IVIX': ['HUB', 'IVIX'], 'all': ['HUB', 'VIX', 'SPX', 'IVIX']},
           'us': {'none': [], 'VIX': ['VIX'], 'HUB': ['HUB'], 'HUB+VIX': ['HUB', 'VIX']}}
S_SPECS = {'india': {'none': [], 'VIX': ['VIX'], 'HUB+VIX': ['HUB', 'VIX'], 'HUB+VIX+SPX': ['HUB', 'VIX', 'SPX']},
           'us': {'none': [], 'VIX': ['VIX'], 'HUB+VIX': ['HUB', 'VIX']}}
GRID = (0., 1e3, 1e4, 1e5, 1e6)


def inputs(m, idx):
    X = expanding_regressors(m, idx)
    look = pd.DatetimeIndex(idx) - pd.Timedelta(days=1)
    def put(s):
        s = s.dropna(); return s.reindex(s.index.union(look)).ffill().reindex(look).to_numpy()
    if m == 'india':
        spx = pd.to_numeric(mdata.hub_levels('us')['.SPX'], errors='coerce').dropna(); q = np.log(spx).diff()
        X['SPX'] = put(q ** 2 / (q ** 2).expanding(250).mean().shift(1))
        iv = pd.to_numeric(mdata.hub_levels(m)['.NIFVIX'], errors='coerce').dropna()
        X['IVIX'] = put((iv / iv.expanding(60).mean().shift(1)) ** 2)
    return X.fillna(1.0)


def fit_skt(e, reset, X):
    """Skewed-t GJR-GARCH-X, nested start from the model without inputs."""
    k = X.shape[1]
    def dec(x):
        w = np.exp(np.clip(x[0], -15, 3)); a = .35 * G.sig(x[1]); g = .35 * G.sig(x[3])
        return (w, a, (G.PU - a - g / 2) * G.sig(x[2]), g, 2.1 + 57.9 * G.sig(x[4]), .95 * np.tanh(x[5]),
                np.exp(np.clip(x[6:6 + k], -20, 2)))
    def nll(x):
        w, a, b, g, nu, lam, d = dec(x)
        s = G.skt_logpdf(e, G.garch_filter(e, reset, w, a, b, g, X, d), nu, lam).sum()
        return -s if np.isfinite(s) else 1e100
    st = [[-2.5, -1.5, 1.5, -2., 0., -.1] + [-4.] * k, [-1.5, -1., 2.5, -1., -1., 0.] + [-2.5] * k]
    if k: st += [[-4., -3., 2.5, -.7, -2., -.1] + [-5.] * k]
    best = min((minimize(nll, np.array(s, float), method='L-BFGS-B', options={'maxiter': 400}) for s in st), key=lambda r: r.fun)
    w, a, b, g, nu, lam, d = dec(best.x)
    return dict(w=w, a=a, b=b, g=g, nu=nu, lam=lam, d=d, nll=float(best.fun))


def fit_pen(e, reset, X, pen):
    """Student-t GARCH-X with a ridge penalty pen * sum(d^2) on the input coefficients."""
    k = X.shape[1]
    def dec(x):
        a = .35 * G.sig(x[1])
        return np.exp(np.clip(x[0], -15, 3)), a, (G.PU - a) * G.sig(x[2]), 2.1 + 57.9 * G.sig(x[3]), np.exp(np.clip(x[4:4 + k], -20, 2))
    def obj(x):
        w, a, b, nu, d = dec(x)
        s = G.t_logpdf(e, G.garch_filter(e, reset, w, a, b, 0., X, d), nu).sum()
        return -s + pen * (d @ d) if np.isfinite(s) else 1e100
    best = min((minimize(obj, np.array(s, float), method='L-BFGS-B', options={'maxiter': 400})
                for s in ([-2.5, -1.5, 1.5, 0.] + [-4.] * k, [-1.5, -1., 2.5, -1.] + [-2.5] * k, [-3., -1.8, 1.2, 0.] + [-1.5] * k)), key=lambda r: r.fun)
    w, a, b, nu, d = dec(best.x)
    return dict(w=w, a=a, b=b, g=0., nu=nu, d=d, nll=float(best.fun))


def skt_cdf(z, nu, lam):
    a, b, _ = G._skt_consts(nu, lam); lo = z < -a / b; s = np.where(lo, 1 - lam, 1 + lam)
    c = tdist.cdf((b * z + a) / s * np.sqrt(nu / (nu - 2)), nu)
    return np.where(lo, (1 - lam) * c, (1 + lam) * c - lam)


def predict(f, e, reset, X):
    h = G.garch_filter(e, reset, f['w'], f['a'], f['b'], f['g'], X, np.asarray(f['d'], float)); s = np.sqrt(h); o = {'h': h}
    skew = 'lam' in f
    o['ls'] = G.skt_logpdf(e, h, f['nu'], f['lam']) if skew else G.t_logpdf(e, h, f['nu'])
    o['u'] = skt_cdf(e / s, f['nu'], f['lam']) if skew else tdist.cdf(e / s * np.sqrt(f['nu'] / (f['nu'] - 2)), f['nu'])
    for al in LEV:
        o[f'var{round(al * 1000)}'], o[f'es{round(al * 1000)}'] = G.skt_var_es(h, f['nu'], f['lam'], al) if skew else G.var_es_t(h, f['nu'], al)
    return o


def job(a):
    m, y = a
    r = index_returns(m); I = inputs(m, r.index); rt = r.to_numpy()
    tr = r.index < f'{y}-01-01'; te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
    mu, sd = rt[tr].mean(), rt[tr].std(); e = (rt - mu) / sd
    reset = np.zeros(len(e), bool); reset[0] = True
    sl = np.flatnonzero(tr | te); keep = te[sl]
    d = pd.DataFrame(index=r.index[te]); d['r'] = rt[te]; rows = []
    def add(name, f, X, cols, **kw):
        o = predict(f, e[sl], reset[sl], X[sl])
        d[f'{name}|sigma'] = np.sqrt(o['h'][keep]) * sd; d[f'{name}|ls'] = o['ls'][keep] - np.log(sd); d[f'{name}|u'] = o['u'][keep]
        for al in LEV:
            for q in ('var', 'es'):
                c = f'{q}{round(al * 1000)}'; d[f'{name}|{c}'] = mu + o[c][keep] * sd
        rows.append(dict(market=m, year=y, model=name, nll=f['nll'], w=f['w'], a=f['a'], b=f['b'], g=f['g'], nu=f['nu'], lam=f.get('lam', np.nan),
                         **{f'd_{c}': v for c, v in zip(cols, f['d'])}, **kw))
    for s, cols in T_SPECS[m].items():
        X = np.ascontiguousarray(I[cols].to_numpy(float).reshape(len(e), len(cols)))
        add('t|' .replace('|', ':') + s, G.fit_garch(e[tr], reset[tr], 't', X=X[tr] if cols else None), X, cols)
    for s, cols in S_SPECS[m].items():
        X = np.ascontiguousarray(I[cols].to_numpy(float).reshape(len(e), len(cols)))
        add('sktgjr:' + s, fit_skt(e[tr], reset[tr], X[tr]), X, cols)
    # penalised HubGARCH: strength chosen on the last two years before the refit date
    cols = ['HUB', 'VIX']; X = np.ascontiguousarray(I[cols].to_numpy(float))
    a0 = r.index < f'{y - 2}-01-01'; v = tr & ~a0; s2 = np.flatnonzero(tr)
    sc = []
    for p in GRID:
        f = fit_pen(e[a0], reset[a0], X[a0], p); sc.append(predict(f, e[s2], reset[s2], X[s2])['ls'][v[s2]].sum())
    p = GRID[int(np.argmax(sc))]
    add('t:HUB+VIX ridge', fit_pen(e[tr], reset[tr], X[tr], p), X, cols, pen=p)
    print(m, y, flush=True)
    return m, d, rows


if __name__ == '__main__':
    jobs = [(m, y) for m in ('india', 'us') for y in range(2026, 2007, -1)]
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(job, jobs))
    for m in ('india', 'us'):
        pd.concat([d for k, d, _ in res if k == m]).sort_index().to_csv(OUT / f'q1_daily_{m}.csv')
    pd.DataFrame([x for _, _, rr in res for x in rr]).to_csv(OUT / 'q1_fits.csv', index=False)
    print('done')
