"""Phase 4 (journal revision), index level, NIFTY 50 and S&P 500, annual refits 2008-2026 (protocol of g04).

A  GARCH(1,1) with other heavy-tailed innovations: GED, normal inverse Gaussian (NIG, skewed), asymmetric Laplace (ALD).
B  CAViaR (asymmetric slope, Engle and Manganelli 2004) for the 1% and 5% VaR, without and with the hub covariates.
C  Gradient boosting (sklearn HistGradientBoosting) forecast of the variance from own lags and hub features;
   VaR from the empirical quantile of training standardised residuals.
D  HubGARCH with a PCA-weighted hub-stress index (first principal component of the correlation matrix of |z|).
Benchmarks: the Student-t GARCH and HubGARCH series of p2_index (results/index_daily_<m>.csv).
Outputs: ../results/p4_index_daily_<m>.csv, p4_index_summary.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.stats import gennorm, norminvgauss, laplace_asymmetric, t as tdist
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G  # noqa: E402
import mdata  # noqa: E402
from g04_stress_hist import expanding_regressors, red_zone  # noqa: E402
from p2_index import index_returns  # noqa: E402
from p3_size_direction import signed_moves  # noqa: E402

OUT = mdata.ROOT / 'results'
LEV = (.01, .025, .05)


# ------------------------------------------------------------------ A: other innovation densities (unit variance)
def dist_obj(kind, p):
    if kind == 'GED':
        sh = p[0]; s = np.sqrt(np.exp(gammaln(1 / sh) - gammaln(3 / sh)))
        return gennorm(sh, loc=0, scale=s)
    if kind == 'NIG':
        a, b = p; g = np.sqrt(a * a - b * b); sc = np.sqrt(g ** 3 / a ** 2)
        return norminvgauss(a, b, loc=-sc * b / g, scale=sc)
    if kind == 'ALD':
        k = p[0]; sc = 1 / np.sqrt(1 / k ** 2 + k ** 2)
        return laplace_asymmetric(k, loc=-sc * (1 / k - k), scale=sc)


def dec_dist(kind, x):
    if kind == 'GED': return [0.5 + 2.5 * G.sig(x[0])]
    if kind == 'NIG':
        a = np.exp(np.clip(x[0], -3, 4)) + 0.05; return [a, a * 0.95 * np.tanh(x[1])]
    if kind == 'ALD': return [np.exp(np.clip(x[0], -1, 1))]


def fit_garch_dist(e, reset, kind):
    X0 = np.zeros((len(e), 0)); nd = 1 if kind != 'NIG' else 2

    def dec(x):
        w = np.exp(np.clip(x[0], -15, 3)); a = .35 * G.sig(x[1]); b = (G.PU - a) * G.sig(x[2])
        return w, a, b, dec_dist(kind, x[3:])

    def nll(x):
        w, a, b, dp = dec(x)
        h = G.garch_filter(e, reset, w, a, b, 0.0, X0, np.zeros(0))
        s = np.sqrt(h)
        ll = dist_obj(kind, dp).logpdf(e / s) - np.log(s)
        v = ll.sum()
        return -v if np.isfinite(v) else 1e100
    starts = {'GED': [[-2.5, -1.5, 1.5, -1.0], [-1.5, -1.0, 2.5, 0.0]],
              'NIG': [[-2.5, -1.5, 1.5, 0.5, -0.1], [-1.5, -1.0, 2.5, 1.5, 0.0]],
              'ALD': [[-2.5, -1.5, 1.5, 0.1], [-1.5, -1.0, 2.5, 0.0]]}[kind]
    best = min((minimize(nll, np.array(s0, float), method='L-BFGS-B', options={'maxiter': 300}) for s0 in starts),
               key=lambda r: r.fun)
    w, a, b, dp = dec(best.x)
    return dict(w=w, a=a, b=b, dp=dp, kind=kind, nll=best.fun)


def fc_garch_dist(f, e, reset):
    X0 = np.zeros((len(e), 0))
    h = G.garch_filter(e, reset, f['w'], f['a'], f['b'], 0.0, X0, np.zeros(0))
    D = dist_obj(f['kind'], f['dp']); s = np.sqrt(h)
    out = dict(h=h, logscore=D.logpdf(e / s) - np.log(s))
    for al in LEV:
        out[f'var{round(al * 1000)}'] = D.ppf(al) * s
    return out


# ------------------------------------------------------------------ B: CAViaR
@njit(cache=True)
def caviar_filter(r, q0, b0, b1, b2, b3, Xh, bh):
    n = r.shape[0]; q = np.empty(n); q[0] = q0
    for t in range(1, n):
        v = b0 + b1 * q[t - 1] + b2 * max(r[t - 1], 0.0) + b3 * max(-r[t - 1], 0.0)
        for j in range(Xh.shape[1]):
            v -= bh[j] * Xh[t, j]
        q[t] = v
    return q


def fit_caviar(r, X, al, hub):
    k = X.shape[1] if hub else 0
    Xh = np.ascontiguousarray(X if hub else np.zeros((len(r), 0)), dtype=np.float64)
    q0 = np.quantile(r[:250], al)

    def obj(x):
        b0, b1, b2, b3 = x[:4]; bh = np.abs(x[4:4 + k]) if k else np.zeros(0)
        if not (-1 < b1 < 0.999):
            return 1e10
        q = caviar_filter(r, q0, b0, b1, b2, b3, Xh, bh)
        u = r - q
        v = np.mean(u * (al - (u < 0)))
        return v if np.isfinite(v) else 1e10
    best = None
    for s in ([q0 * 0.05, 0.9, -0.05, -0.2], [q0 * 0.1, 0.8, -0.1, -0.4], [q0 * 0.02, 0.95, 0.0, -0.1]):
        x0 = np.r_[s, [0.05] * k]
        res = minimize(obj, x0, method='Nelder-Mead', options={'maxiter': 4000, 'xatol': 1e-6, 'fatol': 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    x = best.x
    return dict(x=x, k=k, q0=q0, loss=best.fun)


def fc_caviar(f, r, X, hub):
    Xh = np.ascontiguousarray(X if hub else np.zeros((len(r), 0)), dtype=np.float64)
    x = f['x']; bh = np.abs(x[4:4 + f['k']]) if f['k'] else np.zeros(0)
    return caviar_filter(r, f['q0'], *x[:4], Xh, bh)


# ------------------------------------------------------------------ C: gradient boosting
def ml_features(r, X, Z):
    s = pd.Series(r)
    F = pd.DataFrame({'r1': s.shift(1), 'sq1': (s ** 2).shift(1), 'sq5': (s ** 2).rolling(5).mean().shift(1),
                      'sq22': (s ** 2).rolling(22).mean().shift(1), 'sq66': (s ** 2).rolling(66).mean().shift(1),
                      'neg5': s.clip(upper=0).rolling(5).sum().shift(1)})
    F['HUB'] = X[:, 0]; F['VIX'] = X[:, 1]
    for j in range(Z.shape[1]):
        F[f'z{j}'] = Z[:, j]
    return F


# ------------------------------------------------------------------ D: PCA-weighted hub index (expanding)
def pca_hub(market, idx, upto):
    lv = mdata.hub_levels(market)
    hubs = [h for h in mdata.HUBS[market] if h in lv.columns]
    H = lv[hubs].apply(pd.to_numeric, errors='coerce')
    mv = pd.DataFrame({h: (H[h].diff() if h in mdata.YIELDS else np.log(H[h].where(H[h] > 0)).diff()) for h in hubs})
    mv = mv.where(mv.abs() < mv.abs().quantile(.9999) * 5)
    m = mv.expanding(250).mean().shift(1); s = mv.expanding(250).std().shift(1)
    A = ((mv - m) / s).abs()
    tr = A.loc[:upto].dropna(how='any')
    C = np.corrcoef(tr.to_numpy().T)          # correlation: no single volatile series dominates
    v = np.abs(np.linalg.eigh(C)[1][:, -1]) / tr.std().to_numpy()   # loadings on standardised |z|
    w = v / v.sum()
    hub = (A.fillna(A.mean()) * w).sum(axis=1)
    hub = hub / hub.loc[:upto].mean()
    look = pd.DatetimeIndex(idx) - pd.Timedelta(days=1)
    s_ = hub.dropna()
    return s_.reindex(s_.index.union(look)).ffill().reindex(look).to_numpy(), dict(zip(hubs, w))


def run(m):
    r = index_returns(m); rt = r.to_numpy()
    X = expanding_regressors(m, r.index); Xa = X.to_numpy(float)
    Z = signed_moves(m, r.index).shift(1).fillna(0.0).to_numpy(float)   # known at the previous close
    B = pd.read_csv(OUT / f'index_daily_{m}.csv', index_col=0, parse_dates=True)
    rec, wts = [], []
    for y in range(2008, r.index.max().year + 1):
        tr = r.index < f'{y}-01-01'; te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
        if te.sum() == 0:
            continue
        mu, sd = rt[tr].mean(), rt[tr].std(); e = (rt - mu) / sd
        reset = np.zeros(len(e), bool); reset[0] = True
        sl = np.flatnonzero(tr | te); keep = te[sl]
        d = pd.DataFrame(index=r.index[te]); d['r'] = rt[te]
        # A
        for kind in ('GED', 'NIG', 'ALD'):
            f = fit_garch_dist(e[tr], reset[tr], kind); o = fc_garch_dist(f, e[sl], reset[sl])
            d[f'{kind}|sigma'] = np.sqrt(o['h'][keep]) * sd
            d[f'{kind}|logscore'] = o['logscore'][keep] - np.log(sd)
            for al in LEV:
                d[f'{kind}|var{round(al * 1000)}'] = mu + o[f'var{round(al * 1000)}'][keep] * sd
        # B (raw percent returns)
        rp = rt * 100
        for al in (.01, .05):
            for hub in (False, True):
                f = fit_caviar(rp[tr], Xa[tr], al, hub)
                q = fc_caviar(f, rp[sl], Xa[sl], hub)
                d[f"CAViaR{'-hub' if hub else ''}|var{round(al * 1000)}"] = q[keep] / 100
        # C
        Fe = ml_features(rt * 100, Xa, Z)
        trn = tr & Fe.notna().all(axis=1).to_numpy()
        gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=100,
                                           l2_regularization=1.0, random_state=0)
        gb.fit(Fe[trn], (rt[trn] * 100) ** 2)
        floor = 0.05 * np.var(rt[trn] * 100)
        pred = np.maximum(gb.predict(Fe.fillna(Fe[trn].mean())), floor)
        zt = (rt[trn] * 100) / np.sqrt(pred[trn])
        d['GBM|sigma'] = np.sqrt(pred[te]) / 100
        for al in LEV:
            d[f'GBM|var{round(al * 1000)}'] = np.quantile(zt, al) * np.sqrt(pred[te]) / 100
        # D
        hp, w = pca_hub(m, r.index, f'{y - 1}-12-31'); wts.append(dict(market=m, year=y, **w))
        Xp = np.c_[hp, Xa[:, 1]]; Xp = np.where(np.isfinite(Xp), Xp, 1.0)
        f = G.fit_garch(e[tr], reset[tr], 't', X=Xp[tr])
        o = G.forecast_all({'GARCH-X': f}, e[sl], reset[sl], Xp[sl])['GARCH-X']
        d['HubPCA|sigma'] = np.sqrt(o['h'][keep]) * sd
        for k in (10, 25, 50):
            d[f'HubPCA|var{k}'] = mu + o[f'var{k}'][keep] * sd
        rec.append(d)
        print(m, y, flush=True)
    D = pd.concat(rec)
    for c in B.columns:
        if c.startswith(('GARCH-t|', 'GARCH-X|')):
            D[c] = B[c].reindex(D.index)
    D.to_csv(OUT / f'p4_index_daily_{m}.csv')
    pd.DataFrame(wts).to_csv(OUT / f'p4_pca_weights_{m}.csv', index=False)
    return D


def tick(y, q, al):
    u = y - q
    return u * (al - (u < 0))


def summarise(m, D):
    y = D.r.to_numpy(); rows = []
    # t log score for the reference model, from its sigma and the yearly nu is not stored -> compare densities only among A
    models = ['GARCH-t', 'GARCH-X', 'GED', 'NIG', 'ALD', 'CAViaR', 'CAViaR-hub', 'GBM', 'GBM-own', 'HubPCA']
    for mod in models:
        for k in (10, 25, 50):
            c = f'{mod}|var{k}'
            if c not in D:
                continue
            v = D[c].to_numpy(); ok = np.isfinite(v); al = k / 1000
            hit = y[ok] <= v[ok]
            row = dict(market=m, model=mod, level=al, exc=int(hit.sum()), expected=al * ok.sum(),
                       uc=G.kupiec_p(hit, al), cc=G.christoffersen_p(hit, al),
                       tick=float(np.mean(tick(y[ok], v[ok], al))) * 1e4)
            ref = D[f'GARCH-t|var{k}'].to_numpy()
            dl = tick(y[ok], v[ok], al) - tick(y[ok], ref[ok], al)
            row['dm_tick_vs_t'] = G.nw_t(dl) if mod != 'GARCH-t' else np.nan
            if k == 10:
                x = pd.Series((y <= v).astype(float), index=D.index).rolling(250).sum()
                n = pd.Series(1.0, index=D.index).rolling(250).sum()
                row['red_share'] = float(np.mean([red_zone(a, b) for a, b in zip(x.dropna(), n.dropna())]))
            rows.append(row)
        if f'{mod}|sigma' in D:
            s2 = D[f'{mod}|sigma'].to_numpy() ** 2
            ql = np.log(s2) + y ** 2 / s2
            ref = D['GARCH-t|sigma'].to_numpy() ** 2; qr = np.log(ref) + y ** 2 / ref
            rows.append(dict(market=m, model=mod, level=np.nan, qlike=float(np.mean(ql)),
                             dm_qlike_vs_t=G.nw_t(ql - qr) if mod != 'GARCH-t' else np.nan))
    return rows


if __name__ == '__main__':
    rows = []
    for m in ('india', 'us'):
        D = run(m); rows += summarise(m, D)
    pd.DataFrame(rows).to_csv(OUT / 'p4_index_summary.csv', index=False)
    print('done')
