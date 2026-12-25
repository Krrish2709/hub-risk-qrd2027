"""Phase 3 (journal revision): do hub moves predict the size or the direction of stock returns?

For every stock, with hub information known before the session (moves dated strictly before t, as in mdata):
  Direction:  r_{i,t}   = a + sum_h b_h z_{h,t} + e          z = signed standardised hub moves (+ VIX change;
                                                             India also the previous S&P 500 session)
  Size:       |r_{i,t}| = a + c HUB_t + d VIX_t + e          HUB, VIX exactly as in HubGARCH (mdata.regressors)
  Size, incremental: the same with the stock's own past volatility (mean |r| over the previous 22 sessions)
                     as a control, compared with the own-past-only model.
Estimated on the training sample (2014-2021); evaluated out of sample on 2022 to the end of the data.
In-sample: HAC (Newey-West) Wald / t tests, Benjamini-Hochberg correction across stocks.
Out of sample: R^2 against the training-mean forecast, sign hit rate (direction), incremental R^2 (size).
Outputs: ../results/p3_stock.csv, p3_summary.csv, p3_deciles.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mdata  # noqa: E402

OUT = mdata.ROOT / 'results'


def signed_moves(market, sessions):
    lv = mdata.hub_levels(market)
    hubs = [h for h in mdata.HUBS[market] if h in lv.columns] + ['VXc1']
    H = lv[hubs].apply(pd.to_numeric, errors='coerce')
    mv = pd.DataFrame({h: (H[h].diff() if h in mdata.YIELDS else np.log(H[h].where(H[h] > 0)).diff()) for h in hubs})
    if market == 'india':
        spx = pd.to_numeric(mdata.hub_levels('us')['.SPX'], errors='coerce')
        mv['SPX'] = np.log(spx.where(spx > 0)).diff()
    mv = mv.where(mv.abs() < mv.abs().quantile(.9999) * 5)
    tr = mv.loc[:mdata.TRAIN_END]
    z = (mv - tr.mean()) / tr.std()
    look = pd.DatetimeIndex(sessions) - pd.Timedelta(days=1)
    Z = pd.DataFrame(index=sessions)
    for c in z.columns:
        s = z[c].dropna()
        Z[c] = s.reindex(s.index.union(look)).ffill().reindex(look).to_numpy()
    return Z.fillna(0.0)


def bh(p, q=.05):
    p = np.asarray(p); n = len(p); o = np.sort(p)
    ok = o <= q * np.arange(1, n + 1) / n
    return int(np.max(np.flatnonzero(ok)) + 1) if ok.any() else 0


def oos_r2(y, f, f0):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - f0) ** 2)


def run(market):
    R, _, _ = mdata.stock_returns(market)
    X = mdata.regressors(market, R.index)
    Z = signed_moves(market, R.index)
    if TRADABLE:   # only hub moves fully known at the previous local close: one more session of delay
        Z = Z.shift(1).fillna(0.0)
    part = mdata.partition(R.index)
    trm = part == 'training'; te = ~trm
    rows = []
    dec_size, dec_dir = [], []
    hub_cut = np.quantile(X['HUB'][trm], np.linspace(.1, .9, 9))
    for c in R.columns:
        r = R[c] * 100
        ok = r.notna().to_numpy()
        if (ok & trm).sum() < 500 or (ok & te).sum() < 250:
            continue
        own = r.abs().rolling(22, min_periods=15).mean().shift(1)
        D = pd.DataFrame({'r': r, 'a': r.abs(), 'own': own}).join(Z).join(X)
        D = D[ok & D.own.notna().to_numpy()]
        p_ = mdata.partition(D.index); tr_ = p_ == 'training'; te_ = ~tr_
        zc = list(Z.columns)
        # direction
        Xd = sm.add_constant(D[zc]); md = sm.OLS(D.r[tr_], Xd[tr_]).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        wd = md.wald_test(np.eye(len(zc) + 1)[1:], scalar=True)
        fd = md.predict(Xd[te_]); yd = D.r[te_]
        nz = yd != 0
        hits = int((np.sign(fd[nz]) == np.sign(yd[nz])).sum()); nn = int(nz.sum())
        # size
        Xs = sm.add_constant(D[['HUB', 'VIX']]); ms = sm.OLS(D.a[tr_], Xs[tr_]).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        ws = ms.wald_test(np.eye(3)[1:], scalar=True)
        fs = ms.predict(Xs[te_]); ya = D.a[te_]
        Xo = sm.add_constant(D[['own']]); mo = sm.OLS(D.a[tr_], Xo[tr_]).fit()
        Xso = sm.add_constant(D[['own', 'HUB', 'VIX']]); mso = sm.OLS(D.a[tr_], Xso[tr_]).fit(cov_type='HAC', cov_kwds={'maxlags': 5})
        wso = mso.wald_test(np.eye(4)[2:], scalar=True)
        rows.append(dict(stock=c, n_tr=int(tr_.sum()), n_te=int(te_.sum()),
                         dir_wald_p=float(wd.pvalue), dir_r2_is=md.rsquared, dir_r2_oos=oos_r2(yd, fd, D.r[tr_].mean()),
                         dir_hit=hits / nn, dir_hit_p=binomtest(hits, nn, .5, alternative='greater').pvalue,
                         size_wald_p=float(ws.pvalue), size_t_hub=ms.tvalues['HUB'], size_t_vix=ms.tvalues['VIX'],
                         size_b_hub=ms.params['HUB'], size_r2_is=ms.rsquared, size_r2_oos=oos_r2(ya, fs, D.a[tr_].mean()),
                         inc_wald_p=float(wso.pvalue), inc_t_hub=mso.tvalues['HUB'],
                         inc_r2_oos=oos_r2(ya, mso.predict(Xso[te_]), mo.predict(Xo[te_]))))
        # deciles (out of sample): |r| by HUB decile; realised r by decile of the predicted direction
        dec_size.append(pd.DataFrame({'dec': np.searchsorted(hub_cut, D.HUB[te_]), 'a': ya.to_numpy()}))
        q = np.quantile(md.predict(Xd[tr_]), np.linspace(.1, .9, 9))
        dec_dir.append(pd.DataFrame({'dec': np.searchsorted(q, fd), 'r': yd.to_numpy()}))
    S = pd.DataFrame(rows); S.insert(0, 'market', market)
    ds = pd.concat(dec_size).groupby('dec').a.agg(['mean', 'count'])
    dd = pd.concat(dec_dir).groupby('dec').r.agg(['mean', 'sem', 'count'])
    dec = pd.concat([ds.add_prefix('size_'), dd.add_prefix('dir_')], axis=1).reset_index(); dec.insert(0, 'market', market)
    n = len(S)
    summ = dict(market=market, stocks=n,
                dir_sig_raw=(S.dir_wald_p < .05).mean(), dir_sig_bh=bh(S.dir_wald_p) / n,
                dir_r2_is_med=S.dir_r2_is.median(), dir_r2_oos_med=S.dir_r2_oos.median(), dir_r2_oos_pos=(S.dir_r2_oos > 0).mean(),
                dir_hit_med=S.dir_hit.median(), dir_hit_sig_bh=bh(S.dir_hit_p) / n, dir_hit_sig_raw=(S.dir_hit_p < .05).mean(),
                size_sig_raw=(S.size_wald_p < .05).mean(), size_sig_bh=bh(S.size_wald_p) / n,
                size_t_hub_med=S.size_t_hub.median(), size_t_vix_med=S.size_t_vix.median(),
                size_r2_is_med=S.size_r2_is.median(), size_r2_oos_med=S.size_r2_oos.median(), size_r2_oos_pos=(S.size_r2_oos > 0).mean(),
                inc_sig_bh=bh(S.inc_wald_p) / n, inc_r2_oos_med=S.inc_r2_oos.median(), inc_r2_oos_pos=(S.inc_r2_oos > 0).mean())
    print(market, 'done', n, flush=True)
    return S, summ, dec


TRADABLE = len(sys.argv) > 1 and sys.argv[1] == 'tradable'
SUF = '_tradable' if TRADABLE else ''

if __name__ == '__main__':
    Ss, sm_, ds = [], [], []
    for m in ('india', 'us'):
        S, s, d = run(m); Ss.append(S); sm_.append(s); ds.append(d)
    pd.concat(Ss).to_csv(OUT / f'p3_stock{SUF}.csv', index=False)
    pd.DataFrame(sm_).to_csv(OUT / f'p3_summary{SUF}.csv', index=False)
    pd.concat(ds).to_csv(OUT / f'p3_deciles{SUF}.csv', index=False)
    print('done')
