"""H3: DCC-t portfolio risk, stock universe, both markets.

Volatilities: frozen GARCH-t per stock (params.csv), filtered over the whole sample (restart at gaps and on
2022-01-01, as g01). Standardised residuals z. Correlation:
  CCC  constant: training (2014-2021) correlation of z (pairwise complete)
  DCC  Q_t = (1-a-b) S + a z_{t-1} z_{t-1}' + b Q_{t-1}, S = CCC matrix, R_t = Q_t normalised (Engle, 2002);
       (a, b) by composite likelihood over 300 random stock pairs on training (Pakel et al.); a missing z
       enters as 0 (no update from that stock that day).
Portfolio risk forecasts for the book held at the close of t, for the return of t+1:
  sigma_p = sqrt(w' D R D w), D = GARCH-t volatility forecasts; Student-t VaR/ES with nu fitted on training
  standardised EW-book returns. Books: EW (daily), IV (inverse GARCH-t volatility, daily), MV-DCC and MV-CCC
  (long-only minimum variance, 2% cap, weekly). Competitors for the same book returns: CCC, univariate
  GARCH-t on the book's own returns (fitted on training), historical simulation (250 days).
Tests on validation and test: 1% hits, Kupiec, Christoffersen, FZ0 (1%, 5%), QLIKE; minimum-variance books
compared with g03 execution (two-day delay, 10 bp, weekly) and bootstrap volatility ratios.
Output: results/extensions/dcc_{var,books,params}.csv
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402
from g03_portfolio import bootstrap, metrics, run_book  # noqa: E402
from e02_stock_extensions import project  # noqa: E402

OUT = mdata.ROOT / 'results/extensions'
rng = np.random.default_rng(5)


def garch_t_full(S, P):
    R = S['R']; part = S['part'].to_numpy()
    q = P[P.model.eq('GARCH-t')].set_index('stock').reindex(R.columns)
    n, p = R.shape
    H = np.full((n, p), np.nan); Z = np.full((n, p), np.nan)
    years = R.index.year
    for j, c in enumerate(R.columns):
        r = R[c].to_numpy(); ok = np.isfinite(r)
        if not ok.any() or not np.isfinite(q.loc[c, 'w']):
            continue
        pos = np.flatnonzero(ok)
        e = (r[pos] - q.loc[c, 'mu']) / q.loc[c, 'sd']
        yy = years[pos]
        reset = np.r_[True, np.diff(pos) > 1] | np.r_[True, (yy[1:] >= 2022) & (yy[:-1] < 2022)]
        h = G.garch_filter(e, reset, q.loc[c, 'w'], q.loc[c, 'a'], q.loc[c, 'b'], 0.0, np.zeros((len(e), 0)), np.zeros(0))
        H[pos, j] = h * q.loc[c, 'sd'] ** 2
        Z[pos, j] = e / np.sqrt(h)
    return H, Z, q.mu.to_numpy()


def cl_fit(Z, S, tr, npairs=300):
    p = Z.shape[1]
    i = rng.integers(0, p, npairs); j = (i + 1 + rng.integers(0, p - 1, npairs)) % p
    z1 = np.nan_to_num(Z[tr][:, i]); z2 = np.nan_to_num(Z[tr][:, j])
    s12 = np.nan_to_num(S[i, j])

    def nll(x):
        a = .2 * G.sig(x[0]); b = (.999 - a) * G.sig(x[1])
        q11 = np.ones(npairs); q22 = np.ones(npairs); q12 = s12.copy()
        L = 0.0
        for t in range(1, len(z1)):
            q11 = (1 - a - b) + a * z1[t - 1] ** 2 + b * q11
            q22 = (1 - a - b) + a * z2[t - 1] ** 2 + b * q22
            q12 = (1 - a - b) * s12 + a * z1[t - 1] * z2[t - 1] + b * q12
            rho = np.clip(q12 / np.sqrt(q11 * q22), -.999, .999)
            d = 1 - rho ** 2
            L += np.sum(-.5 * np.log(d) - .5 * (z1[t] ** 2 + z2[t] ** 2 - 2 * rho * z1[t] * z2[t]) / d)
        return -L
    r = minimize(nll, np.array([-3.0, 3.0]), method='L-BFGS-B', options={'maxiter': 60})
    a = .2 * G.sig(r.x[0]); b = (.999 - a) * G.sig(r.x[1])
    return a, b


def minvar_full(Sig, live, cap=.02, iters=250):
    idx = np.flatnonzero(live)
    S = Sig[np.ix_(idx, idx)]
    n = len(idx)
    cap = max(cap, 1.5 / n)
    v = np.ones(n) / np.sqrt(n)
    for _ in range(20):
        v = S @ v; v /= np.linalg.norm(v)
    L = 2 * float(v @ S @ v)
    w = np.full(n, 1 / n)
    for _ in range(iters):
        w = project(w - (2 * S @ w) / L, cap)
    out = np.zeros(len(live)); out[idx] = w
    return out


def run(market):
    S = pickle.load(open(mdata.ROOT / f'results/{market}/forecasts.pkl', 'rb'))
    P = pd.read_csv(mdata.ROOT / f'results/{market}/params.csv')
    R = S['R']; part = S['part'].to_numpy(); idx = R.index
    Rn = R.to_numpy(float); n, p = Rn.shape
    H, Z, mu = garch_t_full(S, P)
    live = np.isfinite(Rn) & np.isfinite(H)
    tr = part == 'training'
    C = pd.DataFrame(Z[tr]).corr(min_periods=250).to_numpy()
    C = np.where(np.isfinite(C), C, 0.0); np.fill_diagonal(C, 1.0)
    # make positive definite
    ev, evec = np.linalg.eigh(C); C = (evec * np.maximum(ev, 1e-4)) @ evec.T; d = np.sqrt(np.diag(C)); C = C / np.outer(d, d)
    a, b = cl_fit(Z, C, tr)
    print(market, 'DCC a=%.4f b=%.4f' % (a, b), flush=True)
    # forecast-time quantities: at close t we know z_t and the GARCH-t forecast for t+1 (H row t+1)
    Hn = np.full_like(H, np.nan); Hn[:-1] = H[1:]
    wk = pd.Series(idx, index=idx).dt.to_period('W'); reb = (wk != wk.shift(-1)).to_numpy()
    Q = C.copy()
    W_iv = np.zeros((n, p)); W_eq = np.zeros((n, p)); W_mvd = np.zeros((n, p)); W_mvc = np.zeros((n, p))
    sig = {k: np.full(n, np.nan) for k in ('EW|DCC', 'EW|CCC', 'IV|DCC', 'IV|CCC', 'MVD|DCC', 'MVD|CCC', 'MVC|DCC', 'MVC|CCC')}
    cur_d = np.zeros(p); cur_c = np.zeros(p)
    start = np.flatnonzero(part == 'validation')[0] - 5
    for t in range(1, n - 1):
        z = np.nan_to_num(Z[t])
        Q = (1 - a - b) * C + a * np.outer(z, z) + b * Q
        if t < start:
            continue
        dq = np.sqrt(np.diag(Q)); Rt = Q / np.outer(dq, dq)
        lv = live[t] & np.isfinite(Hn[t])
        D = np.where(lv, np.sqrt(np.where(np.isfinite(Hn[t]), Hn[t], 0)), 0.0)
        SigD = Rt * np.outer(D, D); SigC = C * np.outer(D, D)
        we = lv / max(lv.sum(), 1)
        wi = np.where(lv & (D > 0), 1 / np.where(D > 0, D, 1), 0); wi = wi / max(wi.sum(), 1e-12)
        if reb[t]:
            cur_d = minvar_full(SigD, lv & (D > 0)); cur_c = minvar_full(SigC, lv & (D > 0))
        wd = cur_d * lv; wc = cur_c * lv
        wd = wd / max(wd.sum(), 1e-12); wc = wc / max(wc.sum(), 1e-12)
        W_eq[t], W_iv[t], W_mvd[t], W_mvc[t] = we, wi, wd, wc
        for k, w in (('EW', we), ('IV', wi), ('MVD', wd), ('MVC', wc)):
            sig[f'{k}|DCC'][t] = np.sqrt(w @ SigD @ w); sig[f'{k}|CCC'][t] = np.sqrt(w @ SigC @ w)
    # realised book returns for t+1 with the weights set at t (risk-model test, no execution delay)
    Rf = np.nan_to_num(Rn - mu[None, :])
    rows = []
    trs = (part == 'training')
    for k, W in (('EW', W_eq), ('IV', W_iv), ('MVD', W_mvd), ('MVC', W_mvc)):
        y = np.full(n, np.nan); y[:-1] = (W[:-1] * Rf[1:]).sum(1)
        # nu from validation standardised returns of the EW book under DCC (fixed before test)
        if k == 'EW':
            vs = (part == 'validation') & np.isfinite(sig['EW|DCC']) & np.isfinite(y)
            zz = y[vs] / sig['EW|DCC'][vs]
            grid = np.linspace(2.5, 30, 276)        # standardised-t degrees of freedom by profile likelihood
            nu = float(grid[np.argmax([G.t_logpdf(zz, np.ones_like(zz), g).sum() for g in grid])]) if vs.sum() > 100 else 6.0
        comp = {}
        for c in ('DCC', 'CCC'):
            s = sig[f'{k}|{c}']
            sc = np.sqrt((nu - 2) / nu)
            comp[c] = {al: (tdist.ppf(al, nu) * sc * s, -tdist.pdf(tdist.ppf(al, nu), nu) / al * (nu + tdist.ppf(al, nu) ** 2) / (nu - 1) * sc * s, s ** 2)
                       for al in (.01, .05)}
        # univariate GARCH-t on the book's own returns (fit on validation, as no training weights exist for MV)
        fitp = (part == 'validation') & np.isfinite(y)
        yy = np.where(np.isfinite(y), y, 0.0)
        m0, s0 = yy[fitp].mean(), yy[fitp].std()
        e = (yy - m0) / s0
        rs = np.zeros(n, bool); rs[0] = True
        f = G.fit_garch(e[fitp], np.r_[True, np.zeros(fitp.sum() - 1, bool)], 't')
        # filter row t uses e[t-1]^2: y[t-1] is the return of session t, known at the close of t, so hu[t]
        # is a valid forecast for y[t] (the return of t+1). Fitted on validation: validation is in sample.
        hu = G.garch_filter(e, rs, f['w'], f['a'], f['b'], 0.0, np.zeros((n, 0)), np.zeros(0))
        comp['UNI-GARCH-t'] = {al: (m0 + G.var_es_t(hu * s0 ** 2, f['nu'], al)[0], m0 + G.var_es_t(hu * s0 ** 2, f['nu'], al)[1], hu * s0 ** 2) for al in (.01, .05)}
        hs_v = {al: pd.Series(y).rolling(250).quantile(al).shift(1).to_numpy() for al in (.01, .05)}
        hs_e = {al: pd.Series(y).rolling(250).apply(lambda x: x[x <= np.quantile(x, al)].mean(), raw=True).shift(1).to_numpy() for al in (.01, .05)}
        comp['HS'] = {al: (hs_v[al], hs_e[al], np.full(n, np.nan)) for al in (.01, .05)}
        for pp in ('validation', 'test', 'forward'):
            sel = (part == pp) & np.isfinite(y)
            for c, dd in comp.items():
                v1, e1, h1 = dd[.01]; v5, e5, _ = dd[.05]
                ok = sel & np.isfinite(v1) & np.isfinite(e1)
                hit = y[ok] <= v1[ok]
                rows.append(dict(market=market, book=k, model=c, partition=pp, days=int(ok.sum()), hit1=hit.mean(),
                                 kupiec1=G.kupiec_p(hit, .01), cc1=G.christoffersen_p(hit, .01),
                                 hit5=float((y[ok] <= v5[ok]).mean()),
                                 fz0_1=float(np.mean(G.fz0(y[ok], v1[ok], e1[ok], .01))),
                                 fz0_5=float(np.mean(G.fz0(y[ok], v5[ok], e5[ok], .05))),
                                 qlike=float(np.mean(np.log(h1[ok]) + y[ok] ** 2 / h1[ok])) if np.isfinite(h1[ok]).all() else np.nan))
    V = pd.DataFrame(rows)
    # minimum-variance books with execution (g03): DCC vs CCC
    rf = S['rf'].reindex(idx).ffill().bfill().to_numpy()
    ser = {}
    for k, W in (('EW', W_eq), ('MV-DCC', W_mvd), ('MV-CCC', W_mvc)):
        ex, expo, _ = run_book(np.where(np.arange(n)[:, None] >= start, W, 0), Rn, rf, reb)
        ser[k] = ex
    Sd = pd.DataFrame(ser, index=idx); Sd['part'] = part
    brows = []
    for pp in ('test', 'forward'):
        sel = Sd.part.eq(pp).to_numpy()
        for k in ser:
            brows.append(dict(market=market, partition=pp, rule=k, **metrics(Sd[k].to_numpy()[sel])))
        if pp == 'test':
            for k, ref in (('MV-DCC', 'EW'), ('MV-CCC', 'EW'), ('MV-DCC', 'MV-CCC')):
                brows.append(dict(market=market, partition=pp, rule=k, ref=ref, **bootstrap(Sd[k].to_numpy()[sel], Sd[ref].to_numpy()[sel])))
    return V, pd.DataFrame(brows), dict(market=market, a=a, b=b, nu=nu, stocks=p)


def main():
    Vs, Bs, Ps = [], [], []
    for m in ('india', 'us'):
        V, B, prm = run(m); Vs.append(V); Bs.append(B); Ps.append(prm)
    V = pd.concat(Vs); B = pd.concat(Bs)
    V.to_csv(OUT / 'dcc_var.csv', index=False); B.to_csv(OUT / 'dcc_books.csv', index=False); pd.DataFrame(Ps).to_csv(OUT / 'dcc_params.csv', index=False)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(Ps))
    print(V[V.partition.eq('test')].round(4).to_string())
    print(B.round(3).to_string())


if __name__ == '__main__':
    main()
