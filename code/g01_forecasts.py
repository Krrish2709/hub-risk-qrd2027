"""Experiment 1: stock-level variance, density and tail forecasts, GARCH-t (main) vs alternatives.

For each stock with >= 500 training returns: demean and scale by training moments, fit every model of
gmodels.MODELS on the training window (2014-2021), then filter forward through validation, test and the
forward window with frozen parameters. The filter restarts at the unconditional variance after any gap of
missing returns (never bridges), and at 2022-01-01 (as the original study).
Outputs (results/<market>/):
  forecasts.pkl   dict model -> DataFrame (sessions x stocks) of raw-unit variance h, and var1/es1/var5/es5,
                  plus 'p_high' (MS) and 'R' (returns), 'part'
  params.csv      per stock x model parameters
  losses.csv      per stock x model x partition: QLIKE, MSE, log score, FZ0(1%,5%), VaR hit rates,
                  Kupiec and Christoffersen p values, ES backtest p value
usage: python3 code/g01_forecasts.py india|us
"""
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402

ROOT = mdata.ROOT


def one(args):
    name, r, X, part = args
    ok = np.isfinite(r)
    tr = (part == 'training') & ok
    if tr.sum() < 500:
        return None
    mu, sd = r[tr].mean(), r[tr].std()
    idx = np.flatnonzero(ok)
    e = (r[idx] - mu) / sd
    gap = np.r_[True, np.diff(idx) > 1]
    pt = part[idx]
    reset = gap | np.r_[True, (pt[1:] != 'training') & (pt[:-1] == 'training')]
    Xs = X[idx]
    m_tr = pt == 'training'
    F = G.fit_all(e[m_tr], reset[m_tr], Xs[m_tr])
    ho = ~m_tr
    out = G.forecast_all(F, e[ho], reset[ho], Xs[ho])
    rows, params = [], []
    eh = e[ho]; ph = pt[ho]
    for m, o in out.items():
        for p in ('validation', 'test', 'forward'):
            s = ph == p
            if s.sum() < 5:
                continue
            h = o['h'][s]; z = eh[s]
            row = dict(stock=name, model=m, partition=p, n=int(s.sum()),
                       qlike=float(np.mean(G.qlike(z, h))), mse=float(np.mean((z * z - h) ** 2)),
                       logscore=float(np.mean(o['logscore'][s])))
            for al in (1, 5):
                v, es = o[f'var{al}'][s], o[f'es{al}'][s]
                hit = z <= v
                row[f'hit{al}'] = float(hit.mean())
                row[f'kupiec{al}'] = G.kupiec_p(hit, al / 100)
                row[f'cc{al}'] = G.christoffersen_p(hit, al / 100)
                row[f'fz0_{al}'] = float(np.mean(G.fz0(z, v, es, al / 100)))
                row[f'esbt{al}'] = G.es_backtest_p(z, v, es, n_boot=500) if s.sum() > 100 else np.nan
            rows.append(row)
    for m, f in F.items():
        d = {k: v for k, v in f.items() if k not in ('params', 'd')}
        if m == 'MS-GARCH':
            d.update(dict(zip(['w0', 'w1', 'a0', 'a1', 'b0', 'b1', 'p00', 'p11'], f['params'])))
        if m == 'GARCH-X':
            d.update({f'd{j}': x for j, x in enumerate(f['d'])})
        params.append(dict(stock=name, model=m, mu=mu, sd=sd, **d))
    # raw-unit series on holdout
    pos = idx[ho]
    ser = {m: {k: v for k, v in o.items()} for m, o in out.items()}
    return name, pos, sd, mu, ser, rows, params


def main(market):
    t0 = time.time()
    out = ROOT / 'results' / market
    out.mkdir(parents=True, exist_ok=True)
    R, ir, rf = mdata.stock_returns(market)
    X = mdata.regressors(market, R.index)
    part = mdata.partition(R.index)
    Xa = X.to_numpy(float)
    jobs = [(c, R[c].to_numpy(float), Xa, part) for c in R.columns]
    res = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one, jobs, chunksize=4)):
            if r is not None:
                res.append(r)
            if i % 50 == 0:
                print(market, i, len(jobs), f'{time.time() - t0:.0f}s', flush=True)
    names = [r[0] for r in res]
    n = len(R)
    store = {'R': R[names], 'part': pd.Series(part, index=R.index), 'X': X, 'index_r': ir, 'rf': rf}
    keys = ['h', 'var1', 'es1', 'var5', 'es5', 'logscore']
    for m in G.MODELS:
        for k in keys + (['p_high'] if m == 'MS-GARCH' else []):
            A = np.full((n, len(names)), np.nan)
            for j, (nm, pos, sd, mu, ser, _, _) in enumerate(res):
                if m in ser:
                    v = ser[m][k]
                    if k == 'h':
                        v = v * sd ** 2
                    elif k.startswith(('var', 'es')):
                        v = mu + v * sd
                    A[pos, j] = v
            store[f'{m}|{k}'] = pd.DataFrame(A, index=R.index, columns=names)
    with open(out / 'forecasts.pkl', 'wb') as f:
        pickle.dump(store, f)
    pd.DataFrame([x for r in res for x in r[5]]).to_csv(out / 'losses.csv', index=False)
    pd.DataFrame([x for r in res for x in r[6]]).to_csv(out / 'params.csv', index=False)
    print(market, 'done', len(names), 'stocks', f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
