"""MS-GARCH expected shortfall, joint significance, estimate correlation and pairwise DM tests. Outputs ../results/q3_*.csv"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G
import mdata
from p2_index import index_returns, llvec
from q1_ablation import inputs
from q2_evaluate_fn import es_du, tick
OUT = mdata.ROOT / 'results'


def ms(a):
    m, y = a; r = index_returns(m); rt = r.to_numpy(); tr = r.index < f'{y}-01-01'; te = r.index.year == y
    mu, sd = rt[tr].mean(), rt[tr].std(); e = (rt - mu) / sd; reset = np.zeros(len(e), bool); reset[0] = True
    f = G.fit_ms(e[tr], reset[tr]); sl = np.flatnonzero(tr | te); k = te[sl]
    p1, H0, H1, _ = G.ms_filter(e[sl], reset[sl], *f['params']); v, es = G.var_es_mix(p1, H0, H1, .025)
    u = (1 - p1) * norm.cdf(e[sl] / np.sqrt(H0)) + p1 * norm.cdf(e[sl] / np.sqrt(H1))
    return m, pd.DataFrame({'r': rt[te], 'var25': mu + v[k] * sd, 'es25': mu + es[k] * sd, 'u': u[k]}, index=r.index[te])


if __name__ == '__main__':
    with ProcessPoolExecutor(6) as ex: R = list(ex.map(ms, [(m, y) for m in ('india', 'us') for y in range(2008, 2027)]))
    rows = []
    for m in ('india', 'us'):
        D = pd.concat([d for k, d in R if k == m]).sort_index(); Q = pd.read_csv(OUT / f'q1_daily_{m}.csv', index_col=0, parse_dates=True); y = D.r.to_numpy(); D.to_csv(OUT / f'q3_msgarch_daily_{m}.csv')
        h = y <= D.var25; L = G.fz0(y, D.var25.to_numpy(), D.es25.to_numpy(), .025); Lt = G.fz0(y, Q['t:none|var25'].to_numpy(), Q['t:none|es25'].to_numpy(), .025)
        rows.append(dict(market=m, model='MS-GARCH', n25=h.sum(), es_ratio=y[h].mean() / D.es25[h].mean(), es_mf=G.es_backtest_p(y, D.var25.to_numpy(), D.es25.to_numpy(), 10000), es_du=es_du(D.u.to_numpy()), fz25=L.mean(), tfz25_vs_t=G.nw_t(L - Lt)))
        for a, b in (('sktgjr:HUB+VIX', 'sktgjr:none'), ('t:HUB+VIX+SPX', 't:HUB+VIX'), ('t:HUB+VIX', 't:VIX'), ('t:all', 't:HUB+VIX+SPX'), ('t:HUB+IVIX', 't:IVIX'), ('sktgjr:HUB+VIX', 't:HUB+VIX')):
            if f'{a}|var10' in Q: print(m, a, 'minus', b, {k: (round((tick(y, Q[f'{a}|var{k}'], k/1000).mean() / tick(y, Q[f'{b}|var{k}'], k/1000).mean() - 1) * 100, 2), round(G.nw_t((tick(y, Q[f'{a}|var{k}'], k / 1000) - tick(y, Q[f'{b}|var{k}'], k / 1000)).to_numpy()), 2)) for k in (10, 25, 50)}, 'fz', round(G.nw_t(G.fz0(y, Q[f'{a}|var25'].to_numpy(), Q[f'{a}|es25'].to_numpy(), .025) - G.fz0(y, Q[f'{b}|var25'].to_numpy(), Q[f'{b}|es25'].to_numpy(), .025)), 2))
        # red zone, two definitions
        for x in ('t:none', 't:HUB+VIX', 'sktgjr:none'):
            c = pd.Series((y <= Q[f'{x}|var10']).to_numpy().astype(float)).rolling(250).sum(); print(m, x, 'red days', int((c >= 10).sum()), 'of', int(c.notna().sum()), len(c))
        # information-matrix correlation of the estimates in the last fit
        r = index_returns(m); X = inputs(m, r.index)[['HUB', 'VIX']].to_numpy(float); tr = r.index < '2026-01-01'; rt = r.to_numpy(); e = (rt[tr] - rt[tr].mean()) / rt[tr].std(); rs = np.zeros(len(e), bool); rs[0] = True
        p = pd.read_csv(OUT / 'index_params.csv'); p = p[(p.market == m) & (p.model == 'GARCH-X')]; th = p.est.to_numpy(); st = 1e-4 * np.maximum(abs(th), 1e-2); f = lambda t: llvec('GARCH-X', t, e, rs, X[tr])
        S = np.column_stack([(f(th + st * (np.arange(6) == i)) - f(th - st * (np.arange(6) == i))) / (2 * st[i]) for i in range(6)]); V = np.linalg.pinv(S.T @ S); s = np.sqrt(np.diag(V))
        print(m, 'corr of estimates', p.param.tolist()); print((V / np.outer(s, s)).round(2)); print('input corr', np.corrcoef(X[tr].T)[0, 1])
    pd.DataFrame(rows).to_csv(OUT / 'q3_msgarch_es.csv', index=False); print(pd.DataFrame(rows).round(3))
    p = pd.read_csv(OUT / 'index_params.csv'); p['t'] = p.est / p.se_robust; p['p2'] = 2 * norm.sf(abs(p.t)); p['p1'] = norm.sf(abs(p.t)); print(p[p.model != 'MS-GARCH'][['market', 'model', 'param', 'est', 'se_robust', 't', 'p1', 'p2']].round(4).to_string())
