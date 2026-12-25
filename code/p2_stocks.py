"""Phase 2 (journal revision), stock level.

For every stock, rebuilds the training sample exactly as g01 (training moments, gap resets) and, at the frozen
parameter estimates stored in results/<market>/params.csv, computes robust (sandwich) standard errors for the
Student-t GARCH and HubGARCH (GARCH-X) parameters, plus the likelihood-ratio test of delta1 = delta2 = 0
(chi-bar-square, both deltas on the boundary under the null).
Outputs: ../results/stock_se_<market>.csv, stock_param_summary.csv, stock_hub_tests.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G  # noqa: E402
import mdata  # noqa: E402
from p2_index import robust_se, llvec, chibar_p  # noqa: E402

OUT = mdata.ROOT / 'results'
PARAMS = Path(__file__).resolve().parents[1] / 'results'


def one(args):
    name, r, X, part, P = args
    ok = np.isfinite(r)
    tr = (part == 'training') & ok
    if tr.sum() < 500:
        return []
    mu, sd = r[tr].mean(), r[tr].std()
    idx = np.flatnonzero(ok)
    e = (r[idx] - mu) / sd
    gap = np.r_[True, np.diff(idx) > 1]
    pt = part[idx]
    reset = gap | np.r_[True, (pt[1:] != 'training') & (pt[:-1] == 'training')]
    m_tr = pt == 'training'
    e, reset, Xs = e[m_tr], reset[m_tr], np.ascontiguousarray(X[idx][m_tr])
    out = []
    for mod, cols in (('GARCH-t', ['w', 'a', 'b', 'nu']), ('GARCH-X', ['w', 'a', 'b', 'nu', 'd0', 'd1'])):
        row = P.get(mod)
        if row is None:
            continue
        th = np.array([row[c] for c in cols], float)
        ll = llvec(mod, th, e, reset, Xs).sum()
        se, _ = robust_se(mod, th, e, reset, Xs)
        d = dict(stock=name, model=mod, ll=ll, nll_stored=row['nll'], n=len(e))
        for c, v, s in zip(['omega', 'alpha', 'beta', 'nu', 'delta1', 'delta2'], th, se):
            d[c] = v; d[f'se_{c}'] = s
        out.append(d)
    return out


def run(m):
    R, _, _ = mdata.stock_returns(m)
    X = mdata.regressors(m, R.index).to_numpy(float)
    part = mdata.partition(R.index)
    P = pd.read_csv(PARAMS / m / 'params.csv')
    Pd = {s: {mod: g.iloc[0].to_dict() for mod, g in gg.groupby('model')} for s, gg in P.groupby('stock')}
    jobs = [(c, R[c].to_numpy(float), X, part, Pd[c]) for c in R.columns if c in Pd]
    rows = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one, jobs, chunksize=8)):
            rows += r
            if i % 100 == 0:
                print(m, i, len(jobs), flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / f'stock_se_{m}.csv', index=False)
    return S, P


def summarise(m, S, P):
    rows = []
    q = lambda s: (s.median(), s.quantile(.25), s.quantile(.75))
    for mod, cols in (('GARCH-t', ['w', 'a', 'b', 'nu']), ('GJR-t', ['w', 'a', 'b', 'g', 'nu']),
                      ('GARCH-X', ['w', 'a', 'b', 'nu', 'd0', 'd1'])):
        g = P[P.model == mod]
        for c in cols:
            med, lo, hi = q(g[c])
            rows.append(dict(market=m, model=mod, param=c, median=med, q25=lo, q75=hi, n=len(g)))
        if mod != 'GARCH-X':
            pers = g.a + g.b + g.g / 2
            med, lo, hi = q(pers); rows.append(dict(market=m, model=mod, param='persistence', median=med, q25=lo, q75=hi, n=len(g)))
    g = P[P.model == 'MS-GARCH']
    for c in ['p00', 'p11']:
        med, lo, hi = q(g[c]); rows.append(dict(market=m, model='MS-GARCH', param=c, median=med, q25=lo, q75=hi, n=len(g)))
    # share of stocks whose parameter is significant at 5% (robust t > 1.96), interior parameters only
    St = S[S.model == 'GARCH-t']
    for c in ['alpha', 'beta', 'nu']:
        t = St[c] / St[f'se_{c}']
        rows.append(dict(market=m, model='GARCH-t', param=f'share_t>1.96_{c}', median=float((t > 1.96).mean()), n=len(St)))
        rows.append(dict(market=m, model='GARCH-t', param=f'median_se_{c}', median=float(St[f'se_{c}'].median()), n=len(St)))
    return rows


def hub_tests(m, P):
    t = P[P.model == 'GARCH-t'].set_index('stock'); x = P[P.model == 'GARCH-X'].set_index('stock')
    c = t.index.intersection(x.index)
    lr = (2 * (t.loc[c, 'nll'] - x.loc[c, 'nll'])).clip(lower=0)
    p = lr.apply(lambda v: chibar_p(v, 2))
    n = len(p); ps = np.sort(p.to_numpy()); bh = ps <= .05 * np.arange(1, n + 1) / n
    nbh = int(np.max(np.flatnonzero(bh)) + 1) if bh.any() else 0
    d0, d1 = x.loc[c, 'd0'], x.loc[c, 'd1']
    return dict(market=m, stocks=n, lr_median=float(lr.median()), share_p05=float((p < .05).mean()),
                share_p01=float((p < .01).mean()), n_bh05=nbh, share_bh05=nbh / n,
                share_d1_pos=float((d0 > 1e-4).mean()), share_d2_pos=float((d1 > 1e-4).mean()),
                share_both_zero=float(((d0 <= 1e-4) & (d1 <= 1e-4)).mean()),
                d1_median=float(d0.median()), d2_median=float(d1.median()))


if __name__ == '__main__':
    summ, tests = [], []
    for m in ('india', 'us'):
        S, P = run(m)
        summ += summarise(m, S, P)
        tests.append(hub_tests(m, P))
        chk = S.assign(diff=(-S.ll - S.nll_stored).abs())
        print(m, 'max |ll - stored|', chk['diff'].max(), flush=True)
    pd.DataFrame(summ).to_csv(OUT / 'stock_param_summary.csv', index=False)
    pd.DataFrame(tests).to_csv(OUT / 'stock_hub_tests.csv', index=False)
    print('done')
