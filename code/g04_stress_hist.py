"""Stress test A: historical crises, out of sample, 2008-2026 (index level, expanding-window refits).

Series: NIFTY 50 (.NSEI) for India, S&P 500 (.SPX) for the US, daily log returns from 2005.
Every model is re-fitted each 1 January on all returns from 2005 to the previous 31 December (first fit on
2005-2007, so 2008 is out of sample) and filtered through the year with frozen parameters.
GARCH-X regressors use expanding standardisation only (moments up to t-1), so nothing after t is used.
Also: historical simulation (HS, 250-day window), the industry benchmark.
Risk-managed index book: exposure min(1, target / sigma_t+1), target = median GARCH-t sigma over 2008-2013,
two-day delay, 10 bp per side; compared with buy-and-hold and with buy-and-hold at the same average exposure.

Pass criteria (fixed before running; reported for every model and episode):
  C1 VaR coverage  number of 1% VaR exceedances in the episode is not in the Basel red zone
                   (binomial P(X <= x) < 0.9999 at p = 0.01)
  C2 ES adequacy   mean realised loss on 2.5%-VaR... (we use 5%) exceedance days / mean forecast ES <= 1.25
  C3 Book          the GARCH-t managed book's max drawdown in the episode is smaller than buy-and-hold's
Full-sample: Kupiec and Christoffersen tests, FZ0 loss, model confidence set on FZ0 (1%) and QLIKE.
Output: results/stress/hist_{market}_{daily,episodes,summary}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402

OUT = mdata.ROOT / 'results/stress'
OUT.mkdir(parents=True, exist_ok=True)
EPISODES = {
    'india': [('GFC', '2008-01-08', '2009-03-09'), ('Euro debt crisis', '2011-07-01', '2011-12-20'),
              ('Taper tantrum', '2013-05-22', '2013-08-28'), ('China devaluation', '2015-08-10', '2016-02-29'),
              ('Demonetisation', '2016-11-08', '2016-12-26'), ('IL&FS default', '2018-08-29', '2018-10-26'),
              ('COVID crash', '2020-02-20', '2020-03-23'), ('COVID aftermath', '2020-03-24', '2020-06-30'),
              ('Rate shock 2022', '2022-01-18', '2022-06-17'), ('FPI selloff 2024-25', '2024-09-27', '2025-03-04'),
              ('Tariff shock 2025', '2025-04-01', '2025-04-30')],
    'us': [('GFC', '2008-01-02', '2009-03-09'), ('Flash crash', '2010-04-23', '2010-07-02'),
           ('US downgrade', '2011-07-22', '2011-10-03'), ('China devaluation', '2015-08-10', '2016-02-11'),
           ('Volmageddon', '2018-01-26', '2018-04-02'), ('Q4 2018', '2018-10-01', '2018-12-24'),
           ('COVID crash', '2020-02-19', '2020-03-23'), ('COVID aftermath', '2020-03-24', '2020-06-30'),
           ('Bear market 2022', '2022-01-03', '2022-10-12'), ('Regional banks 2023', '2023-03-08', '2023-03-31'),
           ('Tariff shock 2025', '2025-04-01', '2025-04-30')],
}
COST = 10 / 1e4
LAG = 2


def expanding_regressors(market, idx):
    lv = mdata.hub_levels(market)
    hubs = [h for h in mdata.HUBS[market] if h in lv.columns]
    H = lv[hubs].apply(pd.to_numeric, errors='coerce')
    mv = pd.DataFrame({h: (H[h].diff() if h in mdata.YIELDS else np.log(H[h].where(H[h] > 0)).diff()) for h in hubs})
    mv = mv.where(mv.abs() < mv.abs().quantile(.9999) * 5)
    m = mv.expanding(250).mean().shift(1); s = mv.expanding(250).std().shift(1)
    hub = ((mv - m) / s).abs().mean(axis=1, skipna=True)
    hub = hub / hub.expanding(250).mean().shift(1)
    vix = pd.to_numeric(lv['VXc1'], errors='coerce')
    vix = (vix / vix.expanding(250).mean().shift(1)) ** 2
    look = pd.DatetimeIndex(idx) - pd.Timedelta(days=1)
    X = pd.DataFrame(index=idx)
    for k, s_ in (('HUB', hub), ('VIX', vix)):
        s_ = s_.dropna()
        X[k] = s_.reindex(s_.index.union(look)).ffill().reindex(look).to_numpy()
    return X.ffill().fillna(1.0)


def red_zone(x, n, p=.01):
    return binom.cdf(x, n, p) >= 0.9999 if n else False


def main(market):
    lv = mdata.hub_levels(market)
    px = pd.to_numeric(lv[mdata.INDEX[market]], errors='coerce').dropna()
    r = np.log(px).diff().dropna()
    r = r[r.abs() < .3]
    X = expanding_regressors(market, r.index)
    rf_series = mdata.stock_returns(market)[2] if market == 'us' else None
    years = range(2008, r.index.max().year + 1)
    roll = r.rolling(250)
    HS = pd.DataFrame(index=r.index)
    for al, q in ((1, .01), (5, .05)):
        HS[f'HS|var{al}'] = roll.quantile(q).shift(1)
        HS[f'HS|es{al}'] = roll.apply(lambda x: x[x <= np.quantile(x, q)].mean(), raw=True).shift(1)
    HS['HS|sigma'] = roll.std().shift(1)
    rec = []
    for y in years:
        tr = r.index < f'{y}-01-01'
        te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
        if te.sum() == 0:
            continue
        rt = r.to_numpy()
        mu, sd = rt[tr].mean(), rt[tr].std()
        e = (rt - mu) / sd
        reset = np.zeros(len(e), bool); reset[0] = True
        Xa = X.to_numpy(float)
        F = G.fit_all(e[tr], reset[tr], Xa[tr])
        # filter from the start (frozen params) so the state entering the year is warm, keep the year only
        sl = np.flatnonzero(tr | te)
        O = G.forecast_all(F, e[sl], reset[sl], Xa[sl])
        keep = te[sl]
        d = pd.DataFrame(index=r.index[te])
        d['r'] = rt[te]
        for m, o in O.items():
            d[f'{m}|sigma'] = np.sqrt(o['h'][keep]) * sd
            for al in (1, 5):
                d[f'{m}|var{al}'] = mu + o[f'var{al}'][keep] * sd
                d[f'{m}|es{al}'] = mu + o[f'es{al}'][keep] * sd
            d[f'{m}|qlike'] = np.log(o['h'][keep] * sd ** 2) + (rt[te] - mu) ** 2 / (o['h'][keep] * sd ** 2)
        for c in HS.columns:
            d[c] = HS[c].reindex(d.index).to_numpy()
        rec.append(d)
        print(market, y, 'fitted', flush=True)
    D = pd.concat(rec)
    models = G.MODELS + ['HS']
    for m in models:
        for al in (1, 5):
            D[f'{m}|fz0_{al}'] = G.fz0(D.r.to_numpy(), D[f'{m}|var{al}'].to_numpy(), D[f'{m}|es{al}'].to_numpy(), al / 100)
    # managed index book on GARCH-t sigma (forecast for t+1 is the next row's sigma)
    ret = np.expm1(D.r.to_numpy())
    rf = (rf_series.reindex(D.index).ffill().bfill().to_numpy() if rf_series is not None else
          (pd.to_numeric(lv['IN3MT=RR'], errors='coerce') / 100 / 252).reindex(D.index).ffill().bfill().to_numpy())
    books = {}
    for m in ('GARCH-t', 'GARCH-X', 'MS-GARCH', 'EWMA'):
        s_next = np.r_[D[f'{m}|sigma'].to_numpy()[1:], np.nan]
        tgt = np.nanmedian(s_next[D.index < '2014-01-01'])
        e = np.minimum(1.0, tgt / s_next); e = np.where(np.isfinite(e), e, 1.0)
        ex = np.zeros(len(e)); ex[LAG:] = e[:-LAG]
        tc = np.zeros(len(e)); tc[LAG:] = np.abs(np.diff(np.r_[0, e]))[:-LAG] * COST
        books[f'VT_{m}'] = ex * ret + (1 - ex) * rf - rf - tc
        books[f'VT_{m}|exposure'] = ex
    books['BH'] = ret - rf
    B = pd.DataFrame(books, index=D.index)
    D = D.join(B)
    D.to_csv(OUT / f'hist_{market}_daily.csv')

    def mdd(x):
        w = np.cumprod(1 + x); return float((w / np.maximum.accumulate(w) - 1).min())
    rows = []
    eps = [('Full 2008-2026', '2008-01-01', '2099-01-01')] + EPISODES[market]
    for name, a, b in eps:
        s = (D.index >= a) & (D.index <= b)
        n = int(s.sum())
        if n == 0:
            continue
        y = D.r.to_numpy()[s]
        for m in models:
            v1 = D[f'{m}|var1'].to_numpy()[s]; v5 = D[f'{m}|var5'].to_numpy()[s]; e5 = D[f'{m}|es5'].to_numpy()[s]
            x1 = int((y <= v1).sum()); x5 = int((y <= v5).sum())
            esr = float(np.mean(-y[y <= v5]) / np.mean(-e5[y <= v5])) if x5 else np.nan
            row = dict(market=market, episode=name, start=a, end=b, days=n, model=m, hits1=x1, exp1=n * .01,
                       hits5=x5, exp5=n * .05, red_zone=bool(red_zone(x1, n)),
                       es_ratio5=esr, fz0_1=float(np.nanmean(D[f'{m}|fz0_1'].to_numpy()[s])),
                       kupiec1=G.kupiec_p(y <= v1, .01), cc1=G.christoffersen_p(y <= v1, .01))
            row['C1_pass'] = not row['red_zone']
            row['C2_pass'] = (esr <= 1.25) if np.isfinite(esr) else True
            rows.append(row)
        bh = D.BH.to_numpy()[s]
        for k in ('VT_GARCH-t', 'VT_GARCH-X', 'VT_MS-GARCH', 'VT_EWMA'):
            x = D[k].to_numpy()[s]; ex = D[k + '|exposure'].to_numpy()[s]
            rows.append(dict(market=market, episode=name, start=a, end=b, days=n, model='BOOK:' + k,
                             book_maxdd=mdd(x), bh_maxdd=mdd(bh), matched_maxdd=mdd(np.mean(ex) * bh),
                             book_return=float(np.prod(1 + x) - 1), bh_return=float(np.prod(1 + bh) - 1),
                             book_vol=float(x.std() * np.sqrt(252)), bh_vol=float(bh.std() * np.sqrt(252)),
                             exposure=float(np.mean(ex)), C3_pass=mdd(x) > mdd(bh)))
    E = pd.DataFrame(rows)
    E.to_csv(OUT / f'hist_{market}_episodes.csv', index=False)
    # model confidence set over the full out-of-sample period
    full = D.index >= '2008-01-01'
    mc = []
    for loss in ('fz0_1', 'fz0_5', 'qlike'):
        ms = [m for m in models if f'{m}|{loss}' in D.columns]
        L = D.loc[full, [f'{m}|{loss}' for m in ms]].to_numpy()
        pv = G.mcs(L, B=1000, block=20)
        for i, m in enumerate(ms):
            mc.append(dict(market=market, loss=loss, model=m, mean=float(np.nanmean(L[:, i])), mcs_p=pv.get(i, np.nan)))
    pd.DataFrame(mc).to_csv(OUT / f'hist_{market}_mcs.csv', index=False)
    pd.set_option('display.width', 250)
    print(E[E.model.isin(['GARCH-t', 'GARCH-X', 'MS-GARCH', 'HS', 'GARCH-N'])].pivot_table(
        index='episode', columns='model', values='hits1', sort=False))
    print(E[E.model.str.startswith('BOOK')][['episode', 'model', 'book_maxdd', 'bh_maxdd', 'matched_maxdd', 'exposure']].round(3).to_string())
    print(pd.DataFrame(mc).round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
