"""Robustness checks for the QRD version.
A  Tick loss of every index VaR model, and Diebold-Mariano tests of HubGARCH (equal and PCA weights) against each.
B  Risk-managed index with three exposure targets: median forecast of 2008-2013 (as published, partly in sample),
   expanding median known at the time (no look-ahead), and with the HubGARCH forecast instead of Student-t GARCH.
C  CAViaR with hubs against CAViaR without hubs.
Outputs: ../results/p5_tick.csv, p5_books.csv, p5_caviar.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G
OUT = Path(__file__).resolve().parents[1] / 'results'
Q = Path(__file__).resolve().parents[1] / 'results/stress'
LAG, COST = 2, 0.001


def tick(y, q, a):
    u = y - q
    return u * (a - (u < 0))


def mdd(x):
    w = np.r_[1, np.cumprod(1 + x)]
    return float((w / np.maximum.accumulate(w) - 1).min())


T, B, C = [], [], []
for m in ('india', 'us'):
    a = pd.read_csv(OUT / f'index_daily_{m}.csv', index_col=0, parse_dates=True)
    b = pd.read_csv(OUT / f'p4_index_daily_{m}.csv', index_col=0, parse_dates=True)
    D = a.join(b[[c for c in b.columns if c not in a.columns]])
    y = D.r.to_numpy()
    mods = sorted({c.split('|')[0] for c in D.columns if '|var' in c})
    for k in (10, 25, 50):
        al = k / 1000
        L = {x: tick(y, D[f'{x}|var{k}'].to_numpy(), al) for x in mods if f'{x}|var{k}' in D}
        for x, l in L.items():
            T.append(dict(market=m, level=al, model=x, tick=np.nanmean(l) * 1e4,
                          t_hub_vs=G.nw_t(L['GARCH-X'] - l) if x != 'GARCH-X' else np.nan,
                          t_pca_vs=G.nw_t(L['HubPCA'] - l) if x != 'HubPCA' else np.nan))
        if 'CAViaR|var%d' % k in D:
            C.append(dict(market=m, level=al, t_hub_minus_nohub=G.nw_t(L['CAViaR-hub'] - L['CAViaR'])))
    H = pd.read_csv(Q / f'hist_{m}_daily.csv', index_col=0, parse_dates=True)
    ret = np.expm1(H.r.to_numpy())
    rf = ret - H.BH.to_numpy()
    for mod in ('GARCH-t', 'GARCH-X'):
        s = np.r_[H[f'{mod}|sigma'].to_numpy()[1:], np.nan]
        fixed = np.full(len(s), np.nanmedian(s[H.index < '2014-01-01']))
        # known at t: forecasts made up to t; expanding median from day 1
        exp = pd.Series(s).expanding(1).median().to_numpy()
        for name, tg in (('fixed 2008-13', fixed), ('expanding', exp)):
            e = np.minimum(1, tg / s); e = np.where(np.isfinite(e), e, 1.)
            ex = np.zeros(len(e)); ex[LAG:] = e[:-LAG]
            tc = np.zeros(len(e)); tc[LAG:] = np.abs(np.diff(np.r_[0, e]))[:-LAG] * COST
            x = ex * ret + (1 - ex) * rf - rf - tc
            row = dict(market=m, forecast=mod, target=name)
            for per, i, j in (('full', '2008', '2099'), ('gfc', '2008-01', '2009-03'), ('2014on', '2014', '2099'), ('covid', '2020-01-15', '2020-04-30')):
                w = (H.index >= pd.Timestamp(i)) & (H.index <= (pd.Timestamp(j) if j != '2099' else pd.Timestamp('2099')))
                row.update({f'{per}_book': mdd(x[w]), f'{per}_bh': mdd((ret - rf)[w]), f'{per}_cash': mdd(ex[w].mean() * (ret - rf)[w])})
            B.append(row)
            if name == 'fixed 2008-13':
                assert np.nanmax(np.abs(x - H[f'VT_{mod}'].to_numpy())) < 1e-9
T = pd.DataFrame(T); B = pd.DataFrame(B); C = pd.DataFrame(C)
T.to_csv(OUT / 'p5_tick.csv', index=False); B.to_csv(OUT / 'p5_books.csv', index=False); C.to_csv(OUT / 'p5_caviar.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
print(T.sort_values(['market', 'level', 'tick']).round(2).to_string()); print(B.round(3).T.to_string()); print(C.round(2))
