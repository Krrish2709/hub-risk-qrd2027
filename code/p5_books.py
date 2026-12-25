"""Risk-managed index without look-ahead (version reported in the paper).

g04_stress_hist.py used the median forecast of 2008-2013 as its volatility target, which is known only at the end of
2013. Here the target for year y is the median volatility of the same model over all days up to 31 December of y-1:
the fitted values of the first estimation sample (2005-2007) followed by the out-of-sample forecasts. Everything else
is unchanged (daily exposure min(1, target/sigma), two-day delay, 10 bp per unit of turnover).
Run after g04_stress_hist.py: it replaces the VT_ columns and BOOK rows of results/stress/hist_* and writes
results/p5_books_nolookahead.csv and p5_fee.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G
from g04_stress_hist import EPISODES, expanding_regressors, LAG, COST
from p2_index import index_returns
R = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parents[1] / 'results'
DST = SRC


def mdd(x):
    w = np.r_[1.0, np.cumprod(1 + x)]
    return float((w / np.maximum.accumulate(w) - 1).min())


def fee(a, b, g):
    k = g / (2 * (1 + g)); U = lambda r: np.mean((1 + r) - k * (1 + r) ** 2)
    return brentq(lambda d: U(a - d) - U(b), -.02, .02) * 252 * 1e4


rows, fees = [], []
for m in ('india', 'us'):
    r = index_returns(m); rt = r.to_numpy(); X = expanding_regressors(m, r.index).to_numpy(float)
    tr = r.index < '2008-01-01'; mu, sd = rt[tr].mean(), rt[tr].std(); e0 = (rt[tr] - mu) / sd
    reset = np.zeros(len(e0), bool); reset[0] = True
    F = G.fit_all(e0, reset, X[tr], models=['GARCH-t', 'GARCH-X', 'MS-GARCH'])
    O = G.forecast_all(F, e0, reset, X[tr])
    D = pd.read_csv(SRC / 'stress' / f'hist_{m}_daily.csv', index_col=0, parse_dates=True)
    ret = np.expm1(D.r.to_numpy()); rf = ret - D.BH.to_numpy(); bh = ret - rf
    E = pd.read_csv(SRC / 'stress' / f'hist_{m}_episodes.csv')
    for mod in ('GARCH-t', 'GARCH-X', 'MS-GARCH', 'EWMA'):
        full = pd.concat([pd.Series(np.sqrt(O[mod]['h']) * sd, index=r.index[tr]), D[f'{mod}|sigma']])
        T = {y: full[full.index < f'{y}-01-01'].median() for y in D.index.year.unique()}
        s = np.r_[D[f'{mod}|sigma'].to_numpy()[1:], np.nan]
        tg = np.array([T[y] for y in D.index.year])
        e = np.minimum(1, tg / s); e = np.where(np.isfinite(e), e, 1.)
        ex = np.zeros(len(e)); ex[LAG:] = e[:-LAG]
        tc = np.zeros(len(e)); tc[LAG:] = np.abs(np.diff(np.r_[0, e]))[:-LAG] * COST
        x = ex * ret + (1 - ex) * rf - rf - tc
        D[f'VT_{mod}'] = x; D[f'VT_{mod}|exposure'] = ex
        if mod in ('GARCH-t', 'GARCH-X'): print(m, mod, 'target ann. vol', {y: round(v * 252 ** .5 * 100, 1) for y, v in T.items() if y in (2008, 2010, 2014, 2020, 2026)})
        for name, a, b in [('Full 2008-2026', '2008-01-01', '2099-01-01'), ('2014-2026', '2014-01-01', '2099-01-01')] + EPISODES[m]:
            w = (D.index >= a) & (D.index <= b)
            row = dict(market=m, model=mod, episode=name, bh=mdd(bh[w]), cash=mdd(ex[w].mean() * bh[w]), book=mdd(x[w]),
                       exposure=ex[w].mean(), full_share=(ex[w] >= .999).mean(), min_exp=ex[w][LAG:].min(),
                       vol_bh=bh[w].std() * 252 ** .5, vol=x[w].std() * 252 ** .5,
                       sr_bh=bh[w].mean() / bh[w].std() * 252 ** .5, sr=x[w].mean() / x[w].std() * 252 ** .5)
            rows.append(row)
            q = (E.model == f'BOOK:VT_{mod}') & (E.episode == name)
            E.loc[q, ['book_maxdd', 'bh_maxdd', 'matched_maxdd', 'exposure']] = [row['book'], row['bh'], row['cash'], row['exposure']]
        if mod in ('GARCH-t', 'GARCH-X'):
            rng = np.random.default_rng(0); n = len(x); B = []
            for _ in range(500):
                ix = ((rng.integers(0, n, n // 60 + 1)[:, None] + np.arange(60)) % n).ravel()[:n]; B.append(fee(x[ix], bh[ix], 10))
            fees.append(dict(market=m, model=mod, fee10=fee(x, bh, 10), lo=np.quantile(B, .05), hi=np.quantile(B, .95)))
    D.to_csv(DST / 'stress' / f'hist_{m}_daily.csv'); E.to_csv(DST / 'stress' / f'hist_{m}_episodes.csv', index=False)
T = pd.DataFrame(rows); T.to_csv(R / 'results/p5_books_nolookahead.csv', index=False)
pd.DataFrame(fees).to_csv(R / 'results/p5_fee.csv', index=False)
pd.set_option('display.width', 250)
print(T[T.model.isin(['GARCH-t', 'GARCH-X'])].round(3).to_string()); print(pd.DataFrame(fees).round(0))
