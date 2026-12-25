"""Phase 2 (journal revision), index level, NIFTY 50 and S&P 500.

(1) Re-runs the annual-refit index backtest of g04/e03 (same data, same refit dates, same models) and records VaR at
    1%, 2.5% and 5%, so the coverage tests can be reported at all three levels.
(2) Parameter estimates with robust (Bollerslev-Wooldridge sandwich) standard errors for the last refit
    (estimation sample 2005 to 31 Dec 2025), and likelihood-ratio tests of the hub coefficients.
(3) Descriptive statistics of index returns (Indian volatility section).
Outputs: ../results/index_daily_<m>.csv, index_backtest.csv, index_params.csv, index_lr.csv, index_descriptive.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, jarque_bera, skew, kurtosis
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G  # noqa: E402
import mdata  # noqa: E402
from g04_stress_hist import expanding_regressors  # noqa: E402

OUT = mdata.ROOT / 'results'
OUT.mkdir(exist_ok=True)
LEVELS = (10, 25, 50)          # VaR keys: 1%, 2.5%, 5%
MODELS = ['GARCH-X', 'GARCH-t', 'GJR-skt', 'GARCH-N', 'MS-GARCH', 'EWMA', 'HS']


def index_returns(m):
    px = pd.to_numeric(mdata.hub_levels(m)[mdata.INDEX[m]], errors='coerce').dropna()
    r = np.log(px).diff().dropna()
    return r[r.abs() < .3]


def backtest(m):
    r = index_returns(m)
    X = expanding_regressors(m, r.index)
    rt = r.to_numpy(); Xa = X.to_numpy(float)
    roll = r.rolling(250)
    rec, last = [], None
    for y in range(2008, r.index.max().year + 1):
        tr = r.index < f'{y}-01-01'
        te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
        if te.sum() == 0:
            continue
        mu, sd = rt[tr].mean(), rt[tr].std()
        e = (rt - mu) / sd
        reset = np.zeros(len(e), bool); reset[0] = True
        F = G.fit_all(e[tr], reset[tr], Xa[tr], models=['GARCH-N', 'GARCH-t', 'GARCH-X', 'MS-GARCH'])
        Fx = {'GJR-skt': G.fit_garch_skt(e[tr], reset[tr], gjr=True)}
        sl = np.flatnonzero(tr | te); keep = te[sl]
        O = G.forecast_all(F, e[sl], reset[sl], Xa[sl])
        O.update(G.forecast_extra(Fx, e[sl], reset[sl]))
        d = pd.DataFrame(index=r.index[te]); d['r'] = rt[te]
        for mod, o in O.items():
            d[f'{mod}|sigma'] = np.sqrt(o['h'][keep]) * sd
            for k in LEVELS:
                d[f'{mod}|var{k}'] = mu + o[f'var{k}'][keep] * sd
        rec.append(d)
        last = dict(year=y, e=e[tr], reset=reset[tr], X=Xa[tr], F={**F, **Fx}, sd=sd)
        print(m, y, flush=True)
    D = pd.concat(rec)
    for k in LEVELS:
        D[f'HS|var{k}'] = roll.quantile(k / 1000).shift(1).reindex(D.index)
    D.to_csv(OUT / f'index_daily_{m}.csv')
    return D, last


def coverage(m, D):
    rows = []
    y = D.r.to_numpy()
    for mod in MODELS:
        for k in LEVELS:
            v = D[f'{mod}|var{k}'].to_numpy(); ok = np.isfinite(v)
            hit = y[ok] <= v[ok]; al = k / 1000
            rows.append(dict(market=m, model=mod, level=al, n=int(ok.sum()), exc=int(hit.sum()),
                             expected=al * ok.sum(), rate=hit.mean(), uc=G.kupiec_p(hit, al),
                             cc=G.christoffersen_p(hit, al)))
    return rows


# ---------------------------------------------------------------- robust standard errors
def llvec(model, th, e, reset, X):
    X0 = np.zeros((len(e), 0))
    if model in ('GARCH-t', 'GARCH-X'):
        w, a, b, nu = th[:4]; d = np.asarray(th[4:], float)
        Xi = np.ascontiguousarray(X if model == 'GARCH-X' else X0, dtype=np.float64)
        h = G.garch_filter(e, reset, w, a, b, 0.0, Xi, d if model == 'GARCH-X' else np.zeros(0))
        return G.t_logpdf(e, h, nu)
    if model == 'GJR-skt':
        w, a, b, g, nu, lam = th
        h = G.garch_filter(e, reset, w, a, b, g, X0, np.zeros(0))
        return G.skt_logpdf(e, h, nu, lam)
    if model == 'MS-GARCH':
        return G.ms_filter(e, reset, *th)[3]
    raise ValueError(model)


def theta(model, f):
    if model == 'GARCH-t': return np.array([f['w'], f['a'], f['b'], f['nu']]), ['omega', 'alpha', 'beta', 'nu']
    if model == 'GARCH-X': return np.r_[f['w'], f['a'], f['b'], f['nu'], f['d']], ['omega', 'alpha', 'beta', 'nu', 'delta1', 'delta2']
    if model == 'GJR-skt': return np.array([f['w'], f['a'], f['b'], f['g'], f['nu'], f['lam']]), ['omega', 'alpha', 'beta', 'gamma', 'nu', 'lambda']
    if model == 'MS-GARCH': return np.array(f['params'], float), ['omega0', 'omega1', 'alpha0', 'alpha1', 'beta0', 'beta1', 'p00', 'p11']


def robust_se(model, th, e, reset, X):
    k = len(th); st = 1e-4 * np.maximum(np.abs(th), 1e-2)
    f0 = lambda t: llvec(model, t, e, reset, X)
    S = np.empty((len(e), k))
    for i in range(k):
        tp, tm = th.copy(), th.copy(); tp[i] += st[i]; tm[i] -= st[i]
        S[:, i] = (f0(tp) - f0(tm)) / (2 * st[i])
    H = np.empty((k, k)); L = lambda t: f0(t).sum()
    for i in range(k):
        for j in range(i, k):
            pp, pm, mp, mm = (th.copy() for _ in range(4))
            pp[i] += st[i]; pp[j] += st[j]; pm[i] += st[i]; pm[j] -= st[j]
            mp[i] -= st[i]; mp[j] += st[j]; mm[i] -= st[i]; mm[j] -= st[j]
            H[i, j] = H[j, i] = (L(pp) - L(pm) - L(mp) + L(mm)) / (4 * st[i] * st[j])
    J = S.T @ S
    try:
        Hi = np.linalg.inv(-H)
        V = Hi @ J @ Hi
        return np.sqrt(np.clip(np.diag(V), 0, None)), np.sqrt(np.clip(np.diag(Hi), 0, None))
    except np.linalg.LinAlgError:
        return np.full(k, np.nan), np.full(k, np.nan)


def chibar_p(lr, k):
    """p-value of an LR test of k parameters on the boundary (delta >= 0): chi-bar-square, binomial weights."""
    from math import comb
    lr = max(lr, 0.0)
    return float(sum(comb(k, j) / 2 ** k * (chi2.sf(lr, j) if j else float(lr <= 0)) for j in range(k + 1)))


def params(m, last):
    e, reset, X, F = last['e'], last['reset'], last['X'], last['F']
    rows = []
    for mod in ('GARCH-t', 'GARCH-X', 'GJR-skt', 'MS-GARCH'):
        th, nm = theta(mod, F[mod])
        se, se_h = robust_se(mod, th, e, reset, X)
        ll = llvec(mod, th, e, reset, X).sum()
        for n_, v, s, sh in zip(nm, th, se, se_h):
            rows.append(dict(market=m, model=mod, param=n_, est=v, se_robust=s, se_hessian=sh, loglik=ll,
                             nobs=len(e), sample_end=f"{last['year'] - 1}-12-31", sd=last['sd']))
    lr = 2 * (F['GARCH-t']['nll'] - F['GARCH-X']['nll'])
    lrrow = dict(market=m, lr=lr, p_chibar=chibar_p(lr, 2), d1=F['GARCH-X']['d'][0], d2=F['GARCH-X']['d'][1])
    return rows, lrrow


def describe(m):
    r = index_returns(m).loc['2008':]
    rows = []
    for lab, s in (('2008-2026', r), ('2008-2013', r.loc['2008':'2013']), ('2014-2019', r.loc['2014':'2019']),
                   ('2020-2026', r.loc['2020':])):
        rr = s.to_numpy()
        sq = rr ** 2
        ac1 = np.corrcoef(sq[1:], sq[:-1])[0, 1]
        rows.append(dict(market=m, period=lab, n=len(rr), mean_ann=rr.mean() * 252 * 100, vol_ann=rr.std() * np.sqrt(252) * 100,
                         skew=skew(rr), exkurt=kurtosis(rr), jb=jarque_bera(rr).statistic, min=rr.min() * 100,
                         max=rr.max() * 100, acf1_sq=ac1, q01=np.quantile(rr, .01) * 100,
                         days_below_m3=int((rr < -.03).sum()), days_below_m5=int((rr < -.05).sum())))
    return rows


if __name__ == '__main__':
    bt, pr, lrs, ds = [], [], [], []
    for m in ('india', 'us'):
        D, last = backtest(m)
        bt += coverage(m, D)
        p_, l_ = params(m, last); pr += p_; lrs.append(l_)
        ds += describe(m)
    pd.DataFrame(bt).to_csv(OUT / 'index_backtest.csv', index=False)
    pd.DataFrame(pr).to_csv(OUT / 'index_params.csv', index=False)
    pd.DataFrame(lrs).to_csv(OUT / 'index_lr.csv', index=False)
    pd.DataFrame(ds).to_csv(OUT / 'index_descriptive.csv', index=False)
    print('done')
