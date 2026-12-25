"""Extensions E1-E4 (criteria fixed before the runs), index level, 2008-2026.

Inputs: results/stress/hist_<m>_daily.csv (out-of-sample, annual refits), hub regressors (expanding).
E1 Basel capital per model; E2 Fleming-Kirby-Ostdiek performance fee; E3 crash early-warning AUC;
E4 HAR spillover between India and the US.
Deviation from the pre-registration: the 97.5% ES (FRTB) is not computed, because the yearly degrees of
freedom were not stored; MS P(high) is not used in E3 for the same reason.
Output: results/extensions/{basel,econ_value,crash_auc,spillover}.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402
from g04_stress_hist import expanding_regressors  # noqa: E402

OUT = mdata.ROOT / 'results/extensions'
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ['GARCH-t', 'Beta-t', 'GJR-t', 'GARCH-X', 'GARCH-N', 'MS-GARCH', 'EWMA', 'HS']
rng = np.random.default_rng(11)


def load(m):
    return pd.read_csv(mdata.ROOT / f'results/stress/hist_{m}_daily.csv', index_col=0, parse_dates=True)


def plus_factor(x):
    """Basel plus-factor for x exceptions in 250 days."""
    return 0.0 if x <= 4 else {5: .40, 6: .50, 7: .65, 8: .75, 9: .85}.get(x, 1.0)


# ------------------------------------------------------------------ E1
def basel(m, D):
    rows = []
    r = D.r.to_numpy()
    for mod in MODELS:
        v1 = D[f'{mod}|var1'].to_numpy()            # 1% quantile of the return (negative)
        var99 = -v1
        hit = (r <= v1).astype(int)
        n = len(r)
        cap = np.full(n, np.nan); zone = np.empty(n, object)
        for t in range(310, n):
            x = hit[t - 250:t].sum()
            k = 3 + plus_factor(x)
            cap[t] = max(var99[t], k * np.nanmean(var99[t - 60:t]))
            zone[t] = 'green' if x <= 4 else ('yellow' if x <= 9 else 'red')
        s = np.isfinite(cap)
        z = pd.Series(zone[s])
        # capital shortfall: days where loss exceeded the capital held
        rows.append(dict(market=m, model=mod, mean_capital=float(np.nanmean(cap)), days=int(s.sum()),
                         share_green=float((z == 'green').mean()), share_yellow=float((z == 'yellow').mean()),
                         share_red=float((z == 'red').mean()),
                         exceptions=int(hit[s].sum()), exp_exceptions=float(.01 * s.sum()),
                         loss_over_capital_days=int((-r[s] > cap[s]).sum()),
                         mean_capital_2008=float(np.nanmean(cap[(D.index.year == 2008)[:n] & s])) if (D.index.year == 2008).any() else np.nan,
                         mean_capital_2020=float(np.nanmean(cap[(D.index.year == 2020) & s]))))
    return rows


# ------------------------------------------------------------------ E2
def econ_value(m, D):
    """Volatility-target book per model (target: 2008-2013 median of that model's sigma, as g04). Fee Delta s.t.
    mean U(r_new - Delta) = mean U(r_base), U = r - gamma/(2(1+gamma)) ... we use the standard quadratic
    utility U = W0[(1+r) - gamma/(2(1+gamma)) (1+r)^2] (Fleming et al. 2001), solved numerically."""
    ret = np.expm1(D.r.to_numpy())
    rf = (ret - D.BH.to_numpy())                     # BH = ret - rf
    books = {}
    for mod in MODELS:
        s_next = np.r_[D[f'{mod}|sigma'].to_numpy()[1:], np.nan]
        tgt = np.nanmedian(s_next[D.index < '2014-01-01'])
        e = np.minimum(1.0, tgt / s_next); e = np.where(np.isfinite(e), e, 1.0)
        ex = np.zeros(len(e)); ex[2:] = e[:-2]
        tc = np.zeros(len(e)); tc[2:] = np.abs(np.diff(np.r_[0, e]))[:-2] * 10e-4
        books[mod] = ex * ret + (1 - ex) * rf - tc          # gross return of the book
    rows = []
    n = len(ret)

    def fee(a, b, g):
        # Delta (per period) solving mean U(a - Delta) = mean U(b)
        c = g / (2 * (1 + g))
        U = lambda x: np.mean((1 + x) - c * (1 + x) ** 2)
        lo, hi = -0.01, 0.01
        ub = U(b)
        for _ in range(60):
            mid = (lo + hi) / 2
            if U(a - mid) > ub:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2 * 252 * 1e4   # bp per year
    idx = [np.arange(n)]
    for _ in range(300):                     # stationary bootstrap (block 20)
        ii = np.empty(n, int); p = rng.integers(n)
        for t in range(n):
            ii[t] = p; p = rng.integers(n) if rng.random() < 1 / 20 else (p + 1) % n
        idx.append(ii)
    for base in ('MS-GARCH', 'HS', 'EWMA', 'GARCH-N', 'BH'):
        b_ = books[base] if base != 'BH' else ret
        for new in ('GARCH-t', 'Beta-t', 'GARCH-X', 'GJR-t'):
            for g in (3, 10):
                vals = [fee(books[new][ii], b_[ii], g) for ii in idx]
                rows.append(dict(market=m, switch_to=new, switch_from=base, gamma=g, fee_bp=vals[0],
                                 lo=np.quantile(vals[1:], .05), hi=np.quantile(vals[1:], .95)))
    return rows


# ------------------------------------------------------------------ E3
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    ok = np.isfinite(s); y, s = y[ok], s[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def crash(m, D):
    px = np.cumsum(D.r.to_numpy())
    n = len(px)
    fwd_min = np.array([px[t + 1:t + 23].min() - px[t] if t + 1 < n else np.nan for t in range(n)])
    y = fwd_min <= np.log(.9)
    y[n - 22:] = False
    valid = np.arange(n) < n - 22
    X = expanding_regressors(m, D.index)
    feats = pd.DataFrame({'sigma_GARCH-t': np.r_[D['GARCH-t|sigma'].to_numpy()[1:], np.nan],
                          'sigma_GARCH-X': np.r_[D['GARCH-X|sigma'].to_numpy()[1:], np.nan],
                          'sigma_MS-GARCH': np.r_[D['MS-GARCH|sigma'].to_numpy()[1:], np.nan],
                          'hub_stress': X['HUB'].shift(-1).to_numpy(),        # known at t (built from dates < t+1)
                          'vix_future': X['VIX'].shift(-1).to_numpy(),
                          'ret_22d': pd.Series(D.r.to_numpy()).rolling(22).sum().to_numpy()}, index=D.index)
    feats['neg_ret_22d'] = -feats.pop('ret_22d')
    rows = []
    for c in feats.columns:
        a = auc(y[valid], feats[c].to_numpy()[valid])
        bs = []
        for _ in range(300):   # block bootstrap of the AUC (block 66 sessions)
            ii = np.concatenate([np.arange(s0, min(s0 + 66, valid.sum())) for s0 in rng.integers(0, valid.sum(), valid.sum() // 66 + 1)])[:valid.sum()]
            bs.append(auc(y[valid][ii], feats[c].to_numpy()[valid][ii]))
        rows.append(dict(market=m, predictor=c, auc=a, lo=np.nanquantile(bs, .05), hi=np.nanquantile(bs, .95),
                         events=int(y[valid].sum()), days=int(valid.sum()), oos='univariate'))
    # out-of-sample logit, refitted each January: GARCH-t sigma alone vs + hub stress + VIX
    from statsmodels.api import Logit, add_constant
    for name, cols in (('GARCH-t sigma', ['sigma_GARCH-t']), ('GARCH-t sigma + hub + VIX', ['sigma_GARCH-t', 'hub_stress', 'vix_future']),
                       ('hub + VIX', ['hub_stress', 'vix_future'])):
        p = np.full(n, np.nan)
        Z = np.log(feats[cols].clip(lower=1e-8)).to_numpy()
        for yr in range(2011, D.index.max().year + 1):
            tr = (D.index.year < yr) & valid & np.isfinite(Z).all(1)
            # training labels must be observable before the year starts: drop the last 22 sessions
            tr[np.flatnonzero(D.index.year < yr)[-22:]] = False
            te = (D.index.year == yr) & np.isfinite(Z).all(1)
            if y[tr].sum() < 5:
                continue
            fit = Logit(y[tr].astype(float), add_constant(Z[tr])).fit(disp=0)
            p[te] = fit.predict(add_constant(Z[te], has_constant='add'))
        s = valid & np.isfinite(p)
        rows.append(dict(market=m, predictor='logit: ' + name, auc=auc(y[s], p[s]), events=int(y[s].sum()), days=int(s.sum()),
                         oos='refit each January 2011-'))
    return rows


# ------------------------------------------------------------------ E4
def spillover():
    lv_i = mdata.hub_levels('india'); lv_u = mdata.hub_levels('us')
    ri = np.log(pd.to_numeric(lv_i['.NSEI'], errors='coerce')).diff().dropna()
    ru = np.log(pd.to_numeric(lv_u['.SPX'], errors='coerce')).diff().dropna()
    vx = np.log(pd.to_numeric(lv_u['VXc1'], errors='coerce')).diff().dropna()
    rows = []
    for tgt, own, other, lab in (('india', ri, ru, 'S&P 500'), ('us', ru, ri, 'NIFTY 50')):
        d = pd.DataFrame({'y': own ** 2})
        rv = own ** 2
        d['d1'] = rv.shift(1); d['w1'] = rv.rolling(5).mean().shift(1); d['m1'] = rv.rolling(22).mean().shift(1)
        idx = d.index
        if tgt == 'india':
            # last US session strictly before the Indian session (US closes after India)
            look = idx - pd.Timedelta(days=1)
            o2 = (other ** 2); o2 = o2.reindex(o2.index.union(look)).ffill().reindex(look).to_numpy()
            vv = vx.reindex(vx.index.union(look)).ffill().reindex(look).to_numpy()
        else:
            # same-calendar-day Indian session closes before the US open
            o2 = (other ** 2).reindex(idx).to_numpy(); vv = np.zeros(len(idx))
        d['x_other'] = o2; d['x_vix'] = np.maximum(vv, 0)
        d = d.dropna()
        d = d.loc['2005-03-01':]
        tr = d.index <= '2021-12-31'; te = d.index >= '2022-01-01'
        out = {}
        for name, cols in (('HAR', ['d1', 'w1', 'm1']), ('HAR + other market', ['d1', 'w1', 'm1', 'x_other']),
                           ('HAR + other market + VIX up', ['d1', 'w1', 'm1', 'x_other', 'x_vix'])):
            if tgt == 'us' and name.endswith('VIX up'):
                continue
            Xtr = np.column_stack([np.ones(tr.sum()), d.loc[tr, cols].to_numpy()])
            b = np.linalg.lstsq(Xtr, d.y[tr].to_numpy(), rcond=None)[0]
            f = np.column_stack([np.ones(te.sum()), d.loc[te, cols].to_numpy()]) @ b
            f = np.maximum(f, 1e-7)
            y = d.y[te].to_numpy()
            out[name] = dict(mse=np.mean((y - f) ** 2), qlike=np.mean(np.log(f) + y / f), coef_other=b[4] if len(b) > 4 else np.nan,
                             qloss=np.log(f) + y / f)
        base = out['HAR']
        for name, o in out.items():
            dq = o['qloss'] - base['qloss']
            rows.append(dict(target=tgt, other=lab, model=name, oos_r2_vs_har=1 - o['mse'] / base['mse'], qlike=o['qlike'],
                             dm_t_qlike_vs_har=G.nw_t(dq) if name != 'HAR' else np.nan, coef_other=o['coef_other'], test_days=int(te.sum())))
    return rows


def main():
    B, E, C = [], [], []
    for m in ('india', 'us'):
        D = load(m)
        B += basel(m, D); E += econ_value(m, D); C += crash(m, D)
    pd.DataFrame(B).to_csv(OUT / 'basel.csv', index=False)
    pd.DataFrame(E).to_csv(OUT / 'econ_value.csv', index=False)
    pd.DataFrame(C).to_csv(OUT / 'crash_auc.csv', index=False)
    S = pd.DataFrame(spillover()); S.to_csv(OUT / 'spillover.csv', index=False)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(B).round(3).to_string()); print(pd.DataFrame(E).round(1).to_string())
    print(pd.DataFrame(C).round(3).to_string()); print(S.round(4).to_string())


if __name__ == '__main__':
    main()
