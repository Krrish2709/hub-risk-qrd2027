"""R1-R3: skewed-t GARCH/GJR, MS-GARCH-t and filtered historical
simulation for the NIFTY 50 and S&P 500, re-fitted every January on all returns since 2005 (as g04), merged with
the g04 models. Outputs results/extensions/tail_{market}_{daily,episodes,basel,mcs}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402
from g04_stress_hist import EPISODES, red_zone  # noqa: E402
from e01_index_extensions import plus_factor  # noqa: E402

OUT = mdata.ROOT / 'results/extensions'
NEW = ['GARCH-skt', 'GJR-skt', 'MS-GARCH-t', 'FHS']
OLD = ['GARCH-t', 'Beta-t', 'GJR-t', 'GARCH-X', 'GARCH-N', 'MS-GARCH', 'EWMA', 'HS']


def run(m):
    D = pd.read_csv(mdata.ROOT / f'results/stress/hist_{m}_daily.csv', index_col=0, parse_dates=True)
    px = pd.to_numeric(mdata.hub_levels(m)[mdata.INDEX[m]], errors='coerce').dropna()
    r = np.log(px).diff().dropna(); r = r[r.abs() < .3]
    rt = r.to_numpy()
    recs = []
    for y in range(2008, r.index.max().year + 1):
        tr = r.index < f'{y}-01-01'; te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
        if te.sum() == 0:
            continue
        mu, sd = rt[tr].mean(), rt[tr].std()
        e = (rt - mu) / sd
        reset = np.zeros(len(e), bool); reset[0] = True
        F = {'GARCH-skt': G.fit_garch_skt(e[tr], reset[tr]), 'GJR-skt': G.fit_garch_skt(e[tr], reset[tr], gjr=True),
             'MS-GARCH-t': G.fit_ms_t(e[tr], reset[tr]), 'GJR-t': G.fit_garch(e[tr], reset[tr], 't', gjr=True)}
        f = F['GJR-t']
        h_tr = G.garch_filter(e[tr], reset[tr], f['w'], f['a'], f['b'], f['g'], np.zeros((tr.sum(), 0)), np.zeros(0))
        resid = e[tr] / np.sqrt(h_tr)
        sl = np.flatnonzero(tr | te)
        O = G.forecast_extra(F, e[sl], reset[sl], resid_tr=resid)
        keep = te[sl]
        d = pd.DataFrame(index=r.index[te])
        for mod, o in O.items():
            d[f'{mod}|sigma'] = np.sqrt(o['h'][keep]) * sd
            for al in (1, 5):
                d[f'{mod}|var{al}'] = mu + o[f'var{al}'][keep] * sd
                d[f'{mod}|es{al}'] = mu + o[f'es{al}'][keep] * sd
            d[f'{mod}|qlike'] = np.log(o['h'][keep] * sd ** 2) + (rt[te] - mu) ** 2 / (o['h'][keep] * sd ** 2)
        d[f'skt_lambda'] = F['GJR-skt']['lam']; d['mst_nu'] = F['MS-GARCH-t']['nu']
        recs.append(d)
        print(m, y, 'lambda GJR-skt %.3f' % F['GJR-skt']['lam'], 'MS-t nu %.1f' % F['MS-GARCH-t']['nu'], flush=True)
    N = pd.concat(recs)
    D = D.join(N, how='left')
    for mod in NEW:
        for al in (1, 5):
            D[f'{mod}|fz0_{al}'] = G.fz0(D.r.to_numpy(), D[f'{mod}|var{al}'].to_numpy(), D[f'{mod}|es{al}'].to_numpy(), al / 100)
    D.to_csv(OUT / f'tail_{m}_daily.csv')
    models = OLD + NEW
    rows = []
    y = D.r.to_numpy()
    for name, a, b in [('Full 2008-2026', '2008-01-01', '2099-01-01')] + EPISODES[m]:
        s = (D.index >= a) & (D.index <= b); n = int(s.sum())
        for mod in models:
            v1 = D[f'{mod}|var1'].to_numpy()[s]; v5 = D[f'{mod}|var5'].to_numpy()[s]; e5 = D[f'{mod}|es5'].to_numpy()[s]
            ys = y[s]; x1 = int((ys <= v1).sum()); x5 = (ys <= v5)
            rows.append(dict(market=m, episode=name, days=n, model=mod, hits1=x1, exp1=.01 * n, red_zone=bool(red_zone(x1, n)),
                             es_ratio5=float(np.mean(-ys[x5]) / np.mean(-e5[x5])) if x5.any() else np.nan,
                             kupiec1=G.kupiec_p(ys <= v1, .01), cc1=G.christoffersen_p(ys <= v1, .01)))
    E = pd.DataFrame(rows); E.to_csv(OUT / f'tail_{m}_episodes.csv', index=False)
    # Basel
    bas = []
    for mod in models:
        v1 = D[f'{mod}|var1'].to_numpy(); hit = (y <= v1).astype(int); var99 = -v1; n = len(y)
        cap = np.full(n, np.nan); red = np.zeros(n, bool); green = np.zeros(n, bool)
        for t in range(310, n):
            x = hit[t - 250:t].sum()
            cap[t] = max(var99[t], (3 + plus_factor(x)) * np.nanmean(var99[t - 60:t]))
            red[t] = x >= 10; green[t] = x <= 4
        s = np.isfinite(cap)
        bas.append(dict(market=m, model=mod, share_red=float(red[s].mean()), share_green=float(green[s].mean()),
                        mean_capital=float(np.nanmean(cap)), exceptions=int(hit[s].sum()), exp=.01 * s.sum()))
    B = pd.DataFrame(bas); B.to_csv(OUT / f'tail_{m}_basel.csv', index=False)
    mc = []
    full = D.index >= '2008-01-01'
    for loss in ('fz0_1', 'fz0_5', 'qlike'):
        ms = [x for x in models if f'{x}|{loss}' in D.columns and not (loss == 'qlike' and x in ('HS', 'FHS'))]
        L = D.loc[full, [f'{x}|{loss}' for x in ms]].to_numpy()
        pv = G.mcs(L, B=1000, block=20)
        for i, x in enumerate(ms):
            mc.append(dict(market=m, loss=loss, model=x, mean=float(np.nanmean(L[:, i])), mcs_p=pv.get(i, np.nan)))
    M = pd.DataFrame(mc); M.to_csv(OUT / f'tail_{m}_mcs.csv', index=False)
    pd.set_option('display.width', 250)
    full = E[E.episode.eq('Full 2008-2026')].set_index('model')
    print(full[['hits1', 'exp1', 'red_zone', 'es_ratio5', 'kupiec1', 'cc1']].round(3))
    print('episodes in red zone:', E[~E.episode.eq('Full 2008-2026')].groupby('model').red_zone.sum().to_dict())
    print(B.round(3).to_string()); print(M.pivot(index='model', columns='loss', values='mcs_p').round(3))


if __name__ == '__main__':
    for mk in sys.argv[1:] or ('india', 'us'):
        run(mk)
