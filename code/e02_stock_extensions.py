"""Extensions E5 and E6 (criteria fixed before the runs), stock level.

E5 Long-only minimum-variance books, weekly rebalance, max weight 2%, covariance = training constant (average)
   correlation x model volatility forecasts (GARCH-t, Beta-t, MS-GARCH, EWMA; 'static' = training volatility).
   Also VT and IV books driven by Beta-t (robustness). Execution and costs as g03.
E6 Multi-horizon variance forecasts (H = 5, 22 sessions): the one-step forecast for t+1 is projected with each
   model's persistence (GARCH/GARCH-t/Beta-t: a+b; GJR: a+b+g/2; GARCH-X: a+b with regressors at their training
   mean; MS-GARCH: stationary-mixture persistence pi0(a0+b0)+pi1(a1+b1), an approximation; EWMA: flat).
   QLIKE against the realised sum of squared demeaned returns; panel DM vs GARCH-t.
Output: results/extensions/{minvar_metrics,minvar_bootstrap,multihorizon}.csv
usage: python3 code/e02_stock_extensions.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402
from g03_portfolio import book_forecasts, bootstrap, metrics, run_book  # noqa: E402

OUT = mdata.ROOT / 'results/extensions'
OUT.mkdir(parents=True, exist_ok=True)
CAP = 0.02


def project(v, cap):
    """Euclidean projection onto {0 <= w <= cap, sum w = 1} (bisection on the shift)."""
    lo, hi = v.min() - cap - 1, v.max() + 1
    for _ in range(60):
        mid = (lo + hi) / 2
        if np.clip(v - mid, 0, cap).sum() > 1:
            lo = mid
        else:
            hi = mid
    return np.clip(v - (lo + hi) / 2, 0, cap)


def minvar(sig, rho, cap=CAP, iters=300):
    """min w' S w, S = rho s s' + (1-rho) diag(s^2); projected gradient."""
    n = len(sig)
    if n * cap < 1:
        cap = 1.5 / n
    w = np.full(n, 1 / n)
    L = 2 * (rho * (sig @ sig) + (1 - rho) * sig.max() ** 2)
    for _ in range(iters):
        g = 2 * (rho * sig * (sig @ w) + (1 - rho) * sig ** 2 * w)
        w = project(w - g / L, cap)
    return w


def e5(market):
    out = mdata.ROOT / 'results' / market
    S = pickle.load(open(out / 'forecasts.pkl', 'rb'))
    R = S['R']; part = S['part'].to_numpy(); idx = R.index
    rf = S['rf'].reindex(idx).ffill().bfill().to_numpy()
    X = S['X'].reindex(idx).to_numpy(float)
    Rn = R.to_numpy(float); n, p = Rn.shape
    live = np.isfinite(Rn)
    tr = part == 'training'; val = part == 'validation'
    C = pd.DataFrame(Rn[tr]).corr(min_periods=250).to_numpy()
    rho = float(np.nanmean(C[np.triu_indices(p, 1)]))
    wk = pd.Series(idx, index=idx).dt.to_period('W')
    reb = (wk != wk.shift(-1)).to_numpy()

    def nxt(A):
        B = np.full_like(A, np.nan); B[:-1] = A[1:]; return B
    vols = {m: np.sqrt(nxt(S[f'{m}|h'].to_numpy())) for m in ('GARCH-t', 'Beta-t', 'MS-GARCH', 'EWMA')}
    vols['static'] = np.repeat(np.nanstd(Rn[tr], axis=0)[None, :], n, 0)
    W = {}
    eq = live / live.sum(1, keepdims=True).clip(1)
    W['EW'] = eq
    keep = np.flatnonzero(reb & (part != 'training'))
    for m, V in vols.items():
        w = np.zeros((n, p))
        for t in keep:
            ok = live[t] & np.isfinite(V[t]) & (V[t] > 0)
            if ok.sum() < 60:
                continue
            w[t, ok] = minvar(V[t, ok], rho)
        W[f'MV_{m}'] = w
    # Beta-t books (robustness)
    rb = np.expm1(R).mean(axis=1, skipna=True).fillna(0)
    sig, *_ = book_forecasts(np.log1p(rb), part, X)
    for m, k in (('Beta-t', 'BT'), ('GARCH-t', 'GT')):
        s = sig[m]; tgt = np.nanmedian(s[val]); e = np.minimum(1.0, tgt / s); e = np.where(np.isfinite(e), e, 1.0)
        W[f'VT_{k}'] = e[:, None] * eq
        h = vols[m]; inv = np.where(live & np.isfinite(h), 1 / h, 0.0)
        W[f'IV_{k}'] = inv / inv.sum(1, keepdims=True).clip(1e-12)
    ser = {}
    for k, w in W.items():
        ex, expo, _ = run_book(w, Rn, rf, reb)
        ser[k] = ex; ser[k + '|exp'] = expo
    Sd = pd.DataFrame(ser, index=idx).iloc[2:]
    Sd['part'] = part[2:]
    rows, boots = [], []
    for pp in ('test', 'forward', 'holdout'):
        sel = (Sd.part.isin(['validation', 'test', 'forward']) if pp == 'holdout' else Sd.part.eq(pp)).to_numpy()
        if sel.sum() < 15:
            continue
        for k in W:
            x = Sd[k].to_numpy()[sel]
            rows.append(dict(market=market, partition=pp, rule=k, exposure=float(Sd[k + '|exp'].to_numpy()[sel].mean()), **metrics(x)))
            if k != 'EW' and pp in ('test', 'holdout'):
                cm = float(Sd[k + '|exp'].to_numpy()[sel].mean())
                for ref, xb in (('EW', Sd.EW.to_numpy()[sel]), ('matched', cm * Sd.EW.to_numpy()[sel]),
                                ('IV_GT', Sd.IV_GT.to_numpy()[sel])):
                    if ref == k:
                        continue
                    boots.append(dict(market=market, partition=pp, rule=k, ref=ref, **bootstrap(x, xb)))
    return rows, boots, rho


def e6(market):
    out = mdata.ROOT / 'results' / market
    S = pickle.load(open(out / 'forecasts.pkl', 'rb'))
    P = pd.read_csv(out / 'params.csv')
    R = S['R']; part = S['part'].to_numpy()
    names = R.columns
    mu = P[P.model.eq('GARCH-t')].set_index('stock').mu.reindex(names).to_numpy()
    y2 = ((R - mu) ** 2).to_numpy()
    n, p = y2.shape
    rows = []

    def pers_unc(m):
        q = P[P.model.eq(m)].set_index('stock').reindex(names)
        sd2 = q.sd.to_numpy() ** 2
        if m == 'MS-GARCH':
            p00, p11 = q.p00.to_numpy(), q.p11.to_numpy()
            pi0 = (1 - p11) / (2 - p00 - p11); pi1 = 1 - pi0
            ph = pi0 * (q.a0 + q.b0).to_numpy() + pi1 * (q.a1 + q.b1).to_numpy()
            unc = (pi0 * q.w0 + pi1 * q.w1).to_numpy() / (1 - ph)
        elif m == 'EWMA':
            return np.ones(p), np.full(p, np.nan)
        else:
            g = q.g.fillna(0).to_numpy() if 'g' in q else 0
            ph = (q.a + q.b).to_numpy() + g / 2
            dsum = sum(q[c].fillna(0).to_numpy() for c in q.columns if c.startswith('d') and c[1:].isdigit())
            unc = (q.w.to_numpy() + dsum) / (1 - ph)
        return ph, unc * sd2
    for H in (5, 22):
        cs = np.vstack([np.zeros((1, p)), np.nancumsum(np.nan_to_num(y2), 0)])
        cnt = np.vstack([np.zeros((1, p)), np.cumsum(np.isfinite(y2), 0)])
        real = np.full((n, p), np.nan)
        for t in range(n - H):
            full = (cnt[t + 1 + H] - cnt[t + 1]) == H
            real[t] = np.where(full, cs[t + 1 + H] - cs[t + 1], np.nan)
        L = {}
        for m in G.MODELS:
            h = S[f'{m}|h'].to_numpy()
            h1 = np.full_like(h, np.nan); h1[:-1] = h[1:]
            ph, unc = pers_unc(m)
            if m == 'EWMA':
                f = H * h1
            else:
                k = np.arange(H)[:, None]
                ph_ = np.clip(ph, 0, .9999)
                f = H * unc[None, :] + (h1 - unc[None, :]) * ((1 - ph_ ** H) / (1 - ph_))[None, :]
            f = np.maximum(f, 1e-10)
            L[m] = np.log(f) + real / f
        for pp in ('test', 'forward'):
            sel = part == pp
            M = pd.DataFrame({m: np.nanmean(np.where(sel[:, None], L[m], np.nan)[sel], axis=1) for m in L}).dropna()
            if len(M) < 10:
                continue
            pv = G.mcs(M.to_numpy(), B=500, block=H) if len(M) > 30 else {}
            for i, m in enumerate(M.columns):
                d = (M[m] - M['GARCH-t']).to_numpy()
                rows.append(dict(market=market, H=H, partition=pp, model=m, qlike=M[m].mean(),
                                 dm_t_vs_garch_t=G.nw_t(d, lags=H) if m != 'GARCH-t' else np.nan,
                                 mcs_p=pv.get(i, np.nan), days=len(M)))
    return rows


def main():
    R5, B5, M6 = [], [], []
    for m in ('india', 'us'):
        r, b, rho = e5(m); R5 += r; B5 += b
        print(m, 'avg correlation', round(rho, 3), flush=True)
        M6 += e6(m)
    pd.DataFrame(R5).to_csv(OUT / 'minvar_metrics.csv', index=False)
    pd.DataFrame(B5).to_csv(OUT / 'minvar_bootstrap.csv', index=False)
    pd.DataFrame(M6).to_csv(OUT / 'multihorizon.csv', index=False)
    pd.set_option('display.width', 250)
    T = pd.DataFrame(R5)
    print(T[T.partition.eq('test')][['market', 'rule', 'ann_return', 'ann_vol', 'sharpe', 'max_dd', 'cvar95', 'exposure']].round(3).to_string())
    B = pd.DataFrame(B5)
    print(B[B.partition.eq('test')][['market', 'rule', 'ref', 'vol_ratio', 'vol_ratio_lo', 'vol_ratio_hi', 'sharpe_diff', 'sharpe_diff_lo', 'sharpe_diff_hi', 'maxdd_diff']].round(3).to_string())
    print(pd.DataFrame(M6).round(3).to_string())


if __name__ == '__main__':
    main()
