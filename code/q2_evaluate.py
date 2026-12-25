"""Evaluation of q1_ablation.py: coverage, 97.5% expected-shortfall backtest, DM tests, Hansen (2005) SPA test,
likelihood-ratio tests and economic value of the managed index. Outputs ../results/q2_*.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G
import mdata
from g04_stress_hist import red_zone
from p2_index import index_returns, chibar_p
OUT = mdata.ROOT / 'results'
QS = mdata.ROOT / 'results/stress'
from q2_evaluate_fn import es_du, tick  # noqa: E402


def boot_idx(T, B=2000, block=10, seed=0):
    rng = np.random.default_rng(seed); new = rng.random((B, T)) < 1 / block; new[:, 0] = True
    st = rng.integers(0, T, (B, T)); ix = np.empty((B, T), np.int32); ix[:, 0] = st[:, 0]
    for t in range(1, T): ix[:, t] = np.where(new[:, t], st[:, t], (ix[:, t - 1] + 1) % T)
    return ix


def spa(L, b, ix):
    """Hansen's consistent SPA p-value. H0: no model in L has a lower expected loss than benchmark column b."""
    d = L[:, [b]] - np.delete(L, b, 1); T = len(d); m = d.mean(0)
    bm = np.stack([d[i].mean(0) for i in ix]); w = np.sqrt(T) * bm.std(0); w = np.maximum(w, 1e-12)
    stat = max(0, (np.sqrt(T) * m / w).max())
    g = m * (np.sqrt(T) * m / w >= -np.sqrt(2 * np.log(np.log(T))))
    return float((np.maximum(0, (np.sqrt(T) * (bm - g) / w).max(1)) >= stat).mean())


cov, S, LR, EC = [], [], [], []
fits = pd.read_csv(OUT / 'q1_fits.csv')
for m in ('india', 'us'):
    D = pd.read_csv(OUT / f'q1_daily_{m}.csv', index_col=0, parse_dates=True); y = D.r.to_numpy()
    P = pd.read_csv(OUT / f'index_daily_{m}.csv', index_col=0, parse_dates=True).reindex(D.index)
    r = index_returns(m); roll = r.rolling(250)
    for mod in ('GARCH-N', 'EWMA'):
        s = P[f'{mod}|sigma'];  mu = P[f'{mod}|var25'] - norm.ppf(.025) * s
        for k in (10, 25, 50): D[f'{mod}|var{k}'] = P[f'{mod}|var{k}']; D[f'{mod}|es{k}'] = mu - norm.pdf(norm.ppf(k / 1000)) / (k / 1000) * s
        D[f'{mod}|u'] = norm.cdf((y - mu) / s)
    for k in (10, 25, 50):
        D[f'HS|var{k}'] = P[f'HS|var{k}']
        D[f'HS|es{k}'] = roll.apply(lambda x: x[x <= np.quantile(x, k / 1000)].mean(), raw=True).shift(1).reindex(D.index)
    M = pd.read_csv(OUT / f'q3_msgarch_daily_{m}.csv', index_col=0, parse_dates=True)   # from q3_extra.py
    for k in (10, 25, 50): D[f'MS-GARCH|var{k}'] = P[f'MS-GARCH|var{k}']; D[f'MS-GARCH|es{k}'] = M.es25 if k == 25 else np.nan
    assert np.allclose(M.var25, P['MS-GARCH|var25'], atol=1e-5); D['MS-GARCH|u'] = M.u
    mods = list(dict.fromkeys(c.split('|')[0] for c in D.columns if '|var10' in c))
    Lt = {k: np.column_stack([tick(y, D[f'{x}|var{k}'].to_numpy(), k / 1000) for x in mods]) for k in (10, 25, 50)}
    pd.DataFrame(Lt[10], index=D.index, columns=mods).rename_axis('Date').to_csv(OUT / f'q1_tick_{m}.csv')   # used by make_figures.py
    Lf = {k: np.column_stack([G.fz0(y, D[f'{x}|var{k}'].to_numpy(), D[f'{x}|es{k}'].to_numpy(), k / 1000) for x in mods]) for k in (10, 25)}
    ref, prop = mods.index('t:none'), mods.index('t:HUB+VIX')
    for i, x in enumerate(mods):
        o = dict(market=m, model=x)
        for k in (10, 25, 50):
            h = y <= D[f'{x}|var{k}'].to_numpy()
            o.update({f'n{k}': int(h.sum()), f'uc{k}': G.kupiec_p(h, k / 1000), f'cc{k}': G.christoffersen_p(h, k / 1000), f'tick{k}': Lt[k][:, i].mean() * 1e4,
                      f'rel{k}': (Lt[k][:, i].mean() / Lt[k][:, ref].mean() - 1) * 100,
                      f't{k}_vs_t': G.nw_t(Lt[k][:, i] - Lt[k][:, ref]) if i != ref else np.nan, f't{k}_vs_hub': G.nw_t(Lt[k][:, i] - Lt[k][:, prop]) if i != prop else np.nan})
        h = pd.Series((y <= D[f'{x}|var10'].to_numpy()).astype(float)).rolling(250).sum().dropna(); o['red'] = np.mean([red_zone(q, 250) for q in h]) * 100
        h25 = pd.Series((y <= D[f'{x}|var25'].to_numpy()).astype(float)).rolling(250).sum().dropna(); o['frtb'] = ((h.values > 12) | (h25.values > 30)).mean() * 100
        v, es = D[f'{x}|var25'].to_numpy(), D[f'{x}|es25'].to_numpy(); hit = y <= v
        o.update(es_ratio=y[hit].mean() / es[hit].mean(), es_mf=G.es_backtest_p(y, v, es, 10000), es_z2=1 - (y * hit / (.025 * es)).mean(),
                 es_du=es_du(D[f'{x}|u'].to_numpy()) if f'{x}|u' in D else np.nan)
        for k in (10, 25): o[f'fz{k}'] = Lf[k][:, i].mean(); o[f'tfz{k}_vs_t'] = G.nw_t(Lf[k][:, i] - Lf[k][:, ref]) if i != ref else np.nan
        if f'{x}|ls' in D: o['ls_t'] = G.nw_t(D['t:none|ls'] - D[f'{x}|ls']) if i != ref else np.nan
        cov.append(o)
    ix = boot_idx(len(y))
    for lab, L in (('tick1', Lt[10]), ('tick2.5', Lt[25]), ('fz2.5', Lf[25])):
        for x in mods: S.append(dict(market=m, loss=lab, bench=x, p=spa(L, mods.index(x), ix)))
    f = fits[(fits.market == m) & (fits.year == 2026)].set_index('model')
    for a, b, k in (('t:none', 't:VIX', 1), ('t:none', 't:HUB', 1), ('t:none', 't:SPX', 1), ('t:none', 't:IVIX', 1), ('t:none', 't:HUB+VIX', 2), ('t:VIX', 't:HUB+VIX', 1), ('t:HUB', 't:HUB+VIX', 1),
                    ('t:HUB+VIX', 't:HUB+VIX+SPX', 1), ('t:HUB+VIX+SPX', 't:all', 1), ('sktgjr:none', 'sktgjr:VIX', 1), ('sktgjr:none', 'sktgjr:HUB+VIX', 2), ('sktgjr:HUB+VIX', 'sktgjr:HUB+VIX+SPX', 1)):
        if b in f.index: lr = 2 * (f.nll[a] - f.nll[b]); LR.append(dict(market=m, small=a, big=b, lr=lr, p=chibar_p(lr, k)))
    # economic value of the managed index
    H = pd.read_csv(QS / f'hist_{m}_daily.csv', index_col=0, parse_dates=True); ret = np.expm1(H.r); bh = H.BH; rf = ret - bh
    for per, a in (('2008-2026', '2008'), ('2014-2026', '2014')):
        w = H.index >= a; ann = lambda x: ((1 + x[w]).prod() ** (252 / w.sum()) - 1) * 100; sr = lambda x: x[w].mean() / x[w].std() * 252 ** .5
        EC.append(dict(market=m, period=per, book='buy and hold', ret=ann(ret), vol=ret[w].std() * 252 ** .5 * 100, sr=sr(bh)))
        for mod in ('GARCH-t', 'GARCH-X'):
            x = H[f'VT_{mod}']; ex = H[f'VT_{mod}|exposure']; to = ex.diff().abs().fillna(0); g = x + to * .001
            be = [c for c in np.arange(0, 500, .5) if sr(g - to * c / 1e4) >= sr(bh)]
            EC.append(dict(market=m, period=per, book=mod, ret=ann(x + rf), vol=(x + rf)[w].std() * 252 ** .5 * 100, sr=sr(x), sr_gross=sr(g), turnover=to[w].mean() * 252, breakeven_bp=max(be) if be else np.nan, exposure=ex[w].mean()))
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 60); pd.set_option('display.max_rows', 200)
C = pd.DataFrame(cov); C.to_csv(OUT / 'q2_coverage.csv', index=False)
for n, z in (('spa', S), ('lr', LR), ('econ', EC)): pd.DataFrame(z).to_csv(OUT / f'q2_{n}.csv', index=False)
print(C[['market', 'model', 'n10', 'uc10', 'cc10', 'n25', 'uc25', 'cc25', 'n50', 'uc50', 'cc50', 'red', 'frtb', 'rel10', 't10_vs_t', 't10_vs_hub', 'rel25', 't25_vs_t', 't50_vs_t', 'ls_t']].round(2).to_string())
print(C[['market', 'model', 'es_ratio', 'es_mf', 'es_z2', 'es_du', 'fz10', 'tfz10_vs_t', 'fz25', 'tfz25_vs_t']].round(3).to_string())
print(pd.DataFrame(S).pivot_table(index=['market', 'bench'], columns='loss', values='p').round(3)); print(pd.DataFrame(LR).round(4).to_string()); print(pd.DataFrame(EC).round(2).to_string())
print(fits[fits.model == 't:HUB+VIX ridge'][['market', 'year', 'pen', 'd_HUB', 'd_VIX']].round(4).to_string())
print(fits[fits.year == 2026].round(4).to_string())
