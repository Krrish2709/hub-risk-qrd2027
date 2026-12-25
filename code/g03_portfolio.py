"""Experiment 2: risk-managed long-only books driven by the volatility models (market agnostic).

Universe: every stock with forecasts. Decision at the close of t with information to t; weights earn the
return of t+LAG (LAG = 2 sessions, the original study's implementable delay). Rebalancing weekly (last session
of each week); weights are held between rebalances; 10 bp per side on every weight change; idle capital earns
the cash rate; all metrics on excess returns. Targets and thresholds are validation-period medians/quantiles,
fixed before the test period is evaluated (validation numbers are partly in-sample; test and forward are clean).

Book-level models are fitted once on the training returns of the equal-weight book (2014-2021) and filtered
forward with frozen parameters.
Rules
  EW         equal weight, fully invested
  EW_CM      EW at a constant exposure equal to VT_GT's validation mean exposure (exposure-matched benchmark)
  VT_EWMA    book exposure min(1, target / EWMA sigma of the EW book)
  VT_GN/GT/GX/MS  same with the book-level GARCH-N / GARCH-t / GARCH-X / MS-GARCH sigma forecast
  IV_GT, IV_GX    fully invested, stock weights proportional to 1 / stock-level sigma forecast
  IVVT_GT    IV_GT weights times VT_GT exposure
  GATE_MS    the original regime gate: stock weight 1 / .5 / 0 when 1 - P(high) > .7 / > .4 / else (stock MS)
  GATE_GT    GARCH-t replacement: stock weight 1 / .5 / 0 when h_t / validation median h is below its
             validation 70th / 90th percentile / above
Output: results/<market>/portfolio_series.csv, portfolio_metrics.csv, portfolio_bootstrap.csv
usage: python3 code/g03_portfolio.py india|us
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402

LAG = 2
COST = float(os.environ.get('BSB_COST_BP', 10)) / 1e4
PPY = 252


def book_forecasts(rb, part, X):
    """Fit book-level models on training, return dict model -> sigma forecast for t+1 made at t (row t)."""
    r = rb.to_numpy(float)
    tr = part == 'training'
    mu, sd = r[tr].mean(), r[tr].std()
    e = (r - mu) / sd
    reset = np.zeros(len(e), bool); reset[0] = True
    F = G.fit_all(e[tr], reset[tr], X[tr])
    # filter through the whole sample with frozen parameters (training part is in-sample)
    O = G.forecast_all(F, e, reset, X)
    sig = {}
    for m, o in O.items():
        h = o['h'] * sd ** 2
        s = np.sqrt(h)
        nxt = np.r_[s[1:], np.nan]            # row t: forecast for t+1 (uses info to t)
        sig[m] = nxt
    return sig, F, O, mu, sd


def run_book(W, R, rf, reb):
    """W: (n, p) target weights decided at close t; held from rebalance to rebalance."""
    n, p = R.shape
    Wh = np.zeros_like(W)
    cur = np.zeros(p)
    for t in range(n):
        if reb[t]:
            cur = np.where(np.isfinite(W[t]), W[t], 0.0)
        Wh[t] = cur
    Rf = np.where(np.isfinite(R), R, 0.0)
    live = np.isfinite(R)
    gross = np.zeros(n); tc = np.zeros(n); expo = np.zeros(n); turn = np.zeros(n)
    dW = np.abs(np.diff(np.vstack([np.zeros((1, p)), Wh]), axis=0)).sum(1)
    for t in range(LAG, n):
        w = Wh[t - LAG] * live[t]
        gross[t] = w @ np.expm1(Rf[t])
        tc[t] = dW[t - LAG] * COST
        expo[t] = w.sum()
        turn[t] = dW[t - LAG]
    cash = np.clip(1 - expo, 0, None)
    ex = gross - tc + cash * rf - rf
    return ex, expo, turn


def metrics(x, expo=None, target=None):
    x = x[np.isfinite(x)]
    if len(x) < 20:
        return {}
    w = np.cumprod(1 + x)
    dd = w / np.maximum.accumulate(w) - 1
    q5 = np.quantile(x, .05); q1 = np.quantile(x, .01)
    dn = np.sqrt(np.mean(np.minimum(x, 0) ** 2)) * np.sqrt(PPY)
    ar = x.mean() * PPY; vol = x.std() * np.sqrt(PPY)
    rv = pd.Series(x).rolling(63).std().dropna() * np.sqrt(PPY)
    out = dict(ann_return=ar, ann_vol=vol, sharpe=ar / vol if vol else np.nan, sortino=ar / dn if dn else np.nan,
               downside_dev=dn, max_dd=dd.min(), calmar=ar / -dd.min() if dd.min() < 0 else np.nan,
               var95=-q5, cvar95=-x[x <= q5].mean(), var99=-q1, cvar99=-x[x <= q1].mean(), worst=-x.min(),
               skew=pd.Series(x).skew(), kurt=pd.Series(x).kurt(),
               vol_of_vol=rv.std() if len(rv) else np.nan, max_rolling_vol=rv.max() if len(rv) else np.nan,
               ulcer=np.sqrt(np.mean(dd ** 2)))
    if expo is not None:
        out['exposure'] = np.nanmean(expo)
    if target is not None and len(rv):
        out['risk_target'] = target
        out['target_mad'] = float(np.mean(np.abs(rv - target)))
        out['share_above_1p5x_target'] = float(np.mean(rv > 1.5 * target))
    return out


def stationary_idx(n, block, rng):
    idx = np.empty(n, int); pos = rng.integers(n)
    for t in range(n):
        idx[t] = pos
        pos = rng.integers(n) if rng.random() < 1 / block else (pos + 1) % n
    return idx


def bootstrap(a, b, B=1000, block=20, seed=1):
    """Differences a - b (or ratios) of risk metrics with stationary-bootstrap 90% intervals."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)

    def stats(x, y):
        def mdd(z):
            w = np.cumprod(1 + z); return (w / np.maximum.accumulate(w) - 1).min()
        def cvar(z):
            q = np.quantile(z, .05); return -z[z <= q].mean()
        return np.array([x.std() / y.std(), cvar(x) - cvar(y), mdd(x) - mdd(y),
                         x.mean() / x.std() * np.sqrt(PPY) - y.mean() / y.std() * np.sqrt(PPY)])
    s0 = stats(a, b)
    bs = np.array([stats(a[i], b[i]) for i in (stationary_idx(n, block, rng) for _ in range(B))])
    lo, hi = np.quantile(bs, [.05, .95], axis=0)
    names = ['vol_ratio', 'cvar95_diff', 'maxdd_diff', 'sharpe_diff']
    return {**{k: v for k, v in zip(names, s0)}, **{k + '_lo': v for k, v in zip(names, lo)},
            **{k + '_hi': v for k, v in zip(names, hi)}}


def main(market):
    out = mdata.ROOT / 'results' / market
    S = pickle.load(open(out / 'forecasts.pkl', 'rb'))
    R = S['R']; part = S['part'].to_numpy(); idx = R.index
    rf = S['rf'].reindex(idx).ffill().bfill().to_numpy()
    X = S['X'].reindex(idx).to_numpy(float)
    n, p = R.shape
    live = np.isfinite(R.to_numpy())
    rb = np.expm1(R).mean(axis=1, skipna=True).fillna(0)          # EW book simple return
    sig, Fb, Ob, mub, sdb = book_forecasts(np.log1p(rb), part, X)
    val = part == 'validation'
    wk = pd.Series(idx, index=idx).dt.to_period('W')
    reb = (wk != wk.shift(-1)).to_numpy()                          # last session of each week
    ewma_b = np.r_[np.sqrt(G.ewma_filter(np.log1p(rb.to_numpy()) - mub, np.r_[True, np.zeros(n - 1, bool)], .94, sdb ** 2))[1:], np.nan]
    sig['EWMA'] = ewma_b

    def book_e(s):
        tgt = np.nanmedian(s[val])
        return np.minimum(1.0, tgt / s), tgt

    def as_w(e):
        e = np.where(np.isfinite(e), e, 1.0)
        cnt = live.sum(1, keepdims=True).clip(1)
        return np.repeat(e[:, None], p, 1) * live / cnt

    def nxt(A):
        B = np.full_like(A, np.nan); B[:-1] = A[1:]; return B
    h_st = {m: nxt(S[f'{m}|h'].to_numpy()) for m in ('GARCH-t', 'GARCH-X')}
    ph = nxt(S['MS-GARCH|p_high'].to_numpy())

    def inv_w(h):
        s = 1 / np.sqrt(h)
        s = np.where(live & np.isfinite(s), s, 0.0)
        return s / s.sum(1, keepdims=True).clip(1e-12)

    def thr(c):
        return np.where(c > .7, 1.0, np.where(c > .4, .5, 0.0))
    eq = live / live.sum(1, keepdims=True).clip(1)
    W, targets = {'EW': eq}, {}
    for name, m in (('VT_EWMA', 'EWMA'), ('VT_GN', 'GARCH-N'), ('VT_GT', 'GARCH-t'), ('VT_GX', 'GARCH-X'), ('VT_MS', 'MS-GARCH')):
        if m in sig:
            e, tgt = book_e(sig[m])
            W[name] = as_w(e)
            targets[name] = tgt * np.sqrt(PPY)
    W['IV_GT'] = inv_w(h_st['GARCH-t'])
    W['IV_GX'] = inv_w(h_st['GARCH-X'])
    W['IVVT_GT'] = W['IV_GT'] * book_e(sig['GARCH-t'])[0][:, None]
    W['GATE_MS'] = thr(1 - ph) * eq
    ratio = h_st['GARCH-t'] / np.nanmedian(np.where(val[:, None], h_st['GARCH-t'], np.nan), axis=0)
    q70, q90 = np.nanquantile(ratio[val], [.7, .9])
    W['GATE_GT'] = np.where(ratio < q70, 1.0, np.where(ratio < q90, .5, 0.0)) * eq
    Rn = R.to_numpy(float)
    ser = {}
    for k, w in W.items():
        ex, expo, turn = run_book(w, Rn, rf, reb)
        ser[k] = ex; ser[k + '|exposure'] = expo; ser[k + '|turnover'] = turn
    c = float(np.mean(ser['VT_GT|exposure'][val]))
    ser['EW_CM'] = c * ser['EW']; ser['EW_CM|exposure'] = c * ser['EW|exposure']
    Sd = pd.DataFrame(ser, index=idx).iloc[LAG:]
    Sd['part'] = part[LAG:]
    Sd['rf'] = rf[LAG:]
    for m, s in sig.items():
        Sd[f'book_sigma|{m}'] = s[LAG:]
    Sd.to_csv(out / 'portfolio_series.csv')
    rules = [k for k in ser if '|' not in k]
    rows, boots = [], []
    for pp in ('validation', 'test', 'forward', 'holdout'):
        sel = (Sd.part.isin(['validation', 'test', 'forward']) if pp == 'holdout' else Sd.part.eq(pp)).to_numpy()
        if sel.sum() < 20:
            continue
        for k in rules:
            x = Sd[k].to_numpy()[sel]
            ex = Sd.get(k + '|exposure')
            mtr = metrics(x, ex.to_numpy()[sel] if ex is not None else None, targets.get(k))
            # exposure-matched EW for this rule
            cm = float(np.nanmean(ex.to_numpy()[sel])) if ex is not None else 1.0
            mm = metrics(cm * Sd['EW'].to_numpy()[sel])
            rows.append(dict(market=market, partition=pp, rule=k, **mtr,
                             **{f'matched_{a}': mm.get(a) for a in ('ann_vol', 'max_dd', 'cvar95', 'cvar99', 'sharpe', 'downside_dev')}))
            if k not in ('EW',) and pp in ('test', 'holdout'):
                for ref, xb in (('EW', Sd['EW'].to_numpy()[sel]), ('matched', cm * Sd['EW'].to_numpy()[sel])):
                    boots.append(dict(market=market, partition=pp, rule=k, ref=ref, **bootstrap(x, xb)))
    M = pd.DataFrame(rows); B = pd.DataFrame(boots)
    M.to_csv(out / 'portfolio_metrics.csv', index=False)
    B.to_csv(out / 'portfolio_bootstrap.csv', index=False)
    json.dump(dict(ew_cm_exposure=c, n_stocks=p, gate_gt_q70=float(q70), gate_gt_q90=float(q90),
                   targets=targets, book_params={m: {k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in f.items()} for m, f in Fb.items()}),
              open(out / 'portfolio_meta.json', 'w'), indent=1, default=float)
    pd.set_option('display.width', 250)
    print(M[M.partition.eq('test')][['rule', 'ann_return', 'ann_vol', 'sharpe', 'max_dd', 'cvar95', 'cvar99', 'exposure',
                                     'target_mad', 'matched_ann_vol', 'matched_max_dd', 'matched_cvar95', 'matched_sharpe']].round(3).to_string())
    print(B[B.partition.eq('test')].round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
