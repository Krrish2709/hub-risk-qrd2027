"""HPC job H1 + H2: stock-level forecasts of all eleven models.

mode frozen   parameters estimated once on 2014-2021, filtered forward to the end (as g01), adds the
              robustness models GARCH-skt, GJR-skt, MS-GARCH-t and FHS to the main comparison  (H1)
mode annual   every model re-estimated each 1 January 2022..2026 on an expanding window, then filtered
              through that year with frozen parameters                                       (H2)
Each task handles a chunk of stocks of one market; output results/robustness/<mode>_<market>_<chunk>.npz
holding per-stock daily losses (QLIKE, negative log score, FZ0 1% and 5%) and 1%/5% VaR hits.
usage: python code/stock_robustness.py --mode frozen|annual --market india|us --chunk K --nchunks N [--workers W]
       python code/stock_robustness.py --collect      (after all chunks; writes results/robustness/summary_*.csv)
"""
import argparse
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402

OUT = mdata.ROOT / 'results/robustness'
ALL = ['GARCH-N', 'GARCH-t', 'GJR-t', 'Beta-t', 'GARCH-X', 'MS-GARCH', 'EWMA', 'GARCH-skt', 'GJR-skt', 'MS-GARCH-t', 'FHS']
LOSSES = ('qlike', 'nlogscore', 'fz0_1', 'fz0_5', 'hit1', 'hit5')


def fit_and_forecast(e, reset, X, tr):
    """Fit all models on e[tr]; forecast all of e (tr part in sample) with frozen parameters."""
    F = G.fit_all(e[tr], reset[tr], X[tr])
    F['GARCH-skt'] = G.fit_garch_skt(e[tr], reset[tr])
    F['GJR-skt'] = G.fit_garch_skt(e[tr], reset[tr], gjr=True)
    F['MS-GARCH-t'] = G.fit_ms_t(e[tr], reset[tr])
    f = F['GJR-t']
    h_tr = G.garch_filter(e[tr], reset[tr], f['w'], f['a'], f['b'], f['g'], np.zeros((tr.sum(), 0)), np.zeros(0))
    O = G.forecast_all({k: v for k, v in F.items() if k in G.MODELS}, e, reset, X)
    O.update(G.forecast_extra(F, e, reset, resid_tr=e[tr] / np.sqrt(h_tr)))
    return O


def losses(O, e, mask):
    out = {}
    for m in ALL:
        o = O[m]
        L = {'qlike': G.qlike(e, o['h']), 'nlogscore': -o['logscore'] if m != 'FHS' else np.full(len(e), np.nan),
             'fz0_1': G.fz0(e, o['var1'], o['es1'], .01), 'fz0_5': G.fz0(e, o['var5'], o['es5'], .05),
             'hit1': (e <= o['var1']).astype(float), 'hit5': (e <= o['var5']).astype(float)}
        for k, v in L.items():
            out[(m, k)] = np.where(mask, v, np.nan)
    return out


def one(args):
    name, r, X, idx, mode = args
    ok = np.isfinite(r)
    years = pd.DatetimeIndex(idx).year
    tr0 = (years <= 2021) & ok
    if tr0.sum() < 500:
        return None
    pos = np.flatnonzero(ok)
    rr = r[pos]; yy = years[pos]; Xs = X[pos]
    gap = np.r_[True, np.diff(pos) > 1]
    n = len(idx)
    res = {k: np.full(n, np.nan) for k in [(m, l) for m in ALL for l in LOSSES]}
    fits = [2022] if mode == 'frozen' else list(range(2022, int(years.max()) + 1))
    for y in fits:
        tr = yy < y
        te = (yy >= y) if mode == 'frozen' else (yy == y)
        if te.sum() == 0:
            continue
        mu, sd = rr[tr].mean(), rr[tr].std()
        e = (rr - mu) / sd
        reset = gap | np.r_[True, (yy[1:] >= y) & (yy[:-1] < y)] if mode == 'frozen' else gap.copy()
        sl = np.flatnonzero(tr | te)
        trm = tr[sl]
        O = fit_and_forecast(e[sl], reset[sl], Xs[sl], trm)
        L = losses(O, e[sl], te[sl])
        for k, v in L.items():
            sel = te[sl]
            res[k][pos[sl][sel]] = v[sel]
    return name, res


def run(mode, market, chunk, nchunks, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    R, ir, rf = mdata.stock_returns(market)
    X = mdata.regressors(market, R.index).to_numpy(float)
    names = list(R.columns)[chunk::nchunks]
    t0 = time.time()
    jobs = [(c, R[c].to_numpy(float), X, R.index, mode) for c in names]
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(one, jobs, chunksize=1)):
            if r is not None:
                out.append(r)
            print(mode, market, chunk, f'{i + 1}/{len(jobs)}', f'{time.time() - t0:.0f}s', flush=True)
    arr = {f'{m}|{l}': np.column_stack([o[1][(m, l)] for o in out]) for m in ALL for l in LOSSES} if out else {}
    np.savez_compressed(OUT / f'{mode}_{market}_{chunk:03d}.npz', stocks=np.array([o[0] for o in out]),
                        dates=R.index.astype('datetime64[ns]').astype('int64'), **{k.replace('|', '__'): v for k, v in arr.items()})


def collect():
    rows, dm, mc = [], [], []
    for mode in ('frozen', 'annual'):
        for market in ('india', 'us'):
            fs = sorted(glob.glob(str(OUT / f'{mode}_{market}_*.npz')))
            if not fs:
                continue
            Z = [np.load(f, allow_pickle=True) for f in fs]
            dates = pd.to_datetime(Z[0]['dates'])
            part = mdata.partition(dates)
            A = {f'{m}|{l}': np.column_stack([z[f'{m}__{l}'] for z in Z if f'{m}__{l}' in z.files])
                 for m in ALL for l in LOSSES}
            nst = A['GARCH-t|qlike'].shape[1]
            for p_ in ('test', 'forward'):
                s = part == p_
                for m in ALL:
                    h1 = A[f'{m}|hit1'][s]
                    hit_rate = np.nanmean(h1)
                    kup = [G.kupiec_p(h1[np.isfinite(h1[:, j]), j].astype(bool), .01) for j in range(nst) if np.isfinite(h1[:, j]).sum() > 20]
                    rows.append(dict(mode=mode, market=market, partition=p_, model=m, stocks=nst,
                                     **{l: float(np.nanmean(A[f'{m}|{l}'][s])) for l in LOSSES},
                                     kupiec_rej1=float(np.mean(np.array(kup) < .05)) if kup else np.nan))
                for loss in ('qlike', 'nlogscore', 'fz0_1', 'fz0_5'):
                    ms = [m for m in ALL if not (loss == 'nlogscore' and m == 'FHS')]
                    M = pd.DataFrame({m: np.nanmean(A[f'{m}|{loss}'][s], axis=1) for m in ms}).dropna()
                    if len(M) < 15:
                        continue
                    for m in ms:
                        if m != 'GARCH-t':
                            d = (M[m] - M['GARCH-t']).to_numpy()
                            dm.append(dict(mode=mode, market=market, partition=p_, loss=loss, model=m, nw_t=G.nw_t(d)))
                    if len(M) > 30:
                        pv = G.mcs(M.to_numpy(), B=1000, block=10)
                        for i, m in enumerate(M.columns):
                            mc.append(dict(mode=mode, market=market, partition=p_, loss=loss, model=m, mean=M[m].mean(), mcs_p=pv[i]))
    pd.DataFrame(rows).to_csv(OUT / 'summary_pooled.csv', index=False)
    pd.DataFrame(dm).to_csv(OUT / 'summary_dm.csv', index=False)
    pd.DataFrame(mc).to_csv(OUT / 'summary_mcs.csv', index=False)
    print(pd.DataFrame(mc).pivot_table(index=['mode', 'market', 'partition', 'model'], columns='loss', values='mcs_p').round(3).to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['frozen', 'annual'])
    ap.add_argument('--market', choices=['india', 'us'])
    ap.add_argument('--chunk', type=int, default=0)
    ap.add_argument('--nchunks', type=int, default=1)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0, help='dry run: first N stocks of the chunk only')
    ap.add_argument('--collect', action='store_true')
    a = ap.parse_args()
    if a.collect:
        collect()
    else:
        if a.limit:
            _orig = mdata.stock_returns
            mdata.stock_returns = lambda m: (lambda R, i, f: (R.iloc[:, :a.limit * a.nchunks], i, f))(*_orig(m))
        run(a.mode, a.market, a.chunk, a.nchunks, a.workers)
