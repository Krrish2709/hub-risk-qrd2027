"""Volatility-model library (market agnostic).

Models for a return series r_t (demeaned with the training mean), all one-step-ahead, h_t uses info to t-1:
  GARCH-N   Gaussian GARCH(1,1)
  GARCH-t   Student-t GARCH(1,1)                         <- main model
  GJR-t     Student-t GJR-GARCH(1,1)
  GARCH-X   Student-t GARCH(1,1) with cross-asset regressors in the variance equation:
            h_t = w + a e_{t-1}^2 + b h_{t-1} + sum_k d_k x_{k,t},  d_k >= 0,
            x_{k,t} >= 0 known before session t (hub stress, global VIX), scaled to training mean 1
  Beta-t    score-driven Student-t GARCH (Harvey, 2013; Creal, Koopman and Lucas, 2013):
            h_t = w + a u_{t-1} + b h_{t-1},  u = (nu+1) e^2 / (nu-2 + e^2/h)  (outliers have bounded impact)
  MS-GARCH  two-state Gaussian Gray-collapsed MS-GARCH(1,1) (benchmark, as the original study)
  EWMA      RiskMetrics lambda 0.94, Gaussian
Parameters are estimated on the training window only and then filtered forward (never re-fitted),
unless a caller re-fits on an expanding window (stress tests).
"""
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import norm, t as tdist, chi2

PU = 0.995
LOG2PI = np.log(2 * np.pi)


# ------------------------------------------------------------------ filters (numba)
@njit(cache=True)
def garch_filter(e, reset, w, a, b, g, X, d):
    """h_t for GARCH / GJR / GARCH-X. X: (n, k) regressors (k may be 0). reset[t]: restart at unconditional."""
    n = e.shape[0]
    k = X.shape[1]
    xbar = 0.0
    for j in range(k):
        xbar += d[j]          # regressors have training mean 1
    pers = a + b + g / 2
    v = (w + xbar) / (1 - pers)
    h = np.empty(n)
    for t in range(n):
        if reset[t] or t == 0:
            h[t] = v
        else:
            x = 0.0
            for j in range(k):
                x += d[j] * X[t, j]
            lev = g if e[t - 1] < 0 else 0.0
            h[t] = w + (a + lev) * e[t - 1] ** 2 + b * h[t - 1] + x
        if h[t] < 1e-12:
            h[t] = 1e-12
    return h


@njit(cache=True)
def betat_filter(e, reset, w, a, b, nu):
    n = e.shape[0]
    v = w / (1 - a - b)
    h = np.empty(n)
    for t in range(n):
        if reset[t] or t == 0:
            h[t] = v
        else:
            x = e[t - 1] ** 2
            u = (nu + 1) * x / (nu - 2 + x / h[t - 1])
            h[t] = w + a * u + b * h[t - 1]
        if h[t] < 1e-12:
            h[t] = 1e-12
    return h


@njit(cache=True)
def ms_filter(e, reset, w0, w1, a0, a1, b0, b1, p00, p11):
    """Gray filter. Returns predicted P(state 1|F_{t-1}), h0, h1, and the log predictive density."""
    n = e.shape[0]
    pred1 = np.empty(n); H0 = np.empty(n); H1 = np.empty(n); ll = np.empty(n)
    pi0 = (1 - p11) / (2 - p00 - p11); pi1 = 1 - pi0
    v = (pi0 * w0 + pi1 * w1) / (1 - pi0 * (a0 + b0) - pi1 * (a1 + b1))
    if v <= 0 or not np.isfinite(v):
        v = 1.0
    q0 = pi0; q1 = pi1; h0 = v; h1 = v
    for i in range(n):
        if reset[i] or i == 0:
            q0 = pi0; q1 = pi1; h0 = v; h1 = v
            lag = v
        else:
            lag = e[i - 1] ** 2
        p0 = q0 * p00 + q1 * (1 - p11); p1 = 1 - p0
        eh = q0 * h0 + q1 * h1
        h0 = max(1e-12, w0 + a0 * lag + b0 * eh)
        h1 = max(1e-12, w1 + a1 * lag + b1 * eh)
        pred1[i] = p1; H0[i] = h0; H1[i] = h1
        x = e[i] * e[i]
        A = np.log(max(p0, 1e-300)) - .5 * (LOG2PI + np.log(h0) + x / h0)
        B = np.log(max(p1, 1e-300)) - .5 * (LOG2PI + np.log(h1) + x / h1)
        m = A if A > B else B
        l = m + np.log(np.exp(A - m) + np.exp(B - m))
        ll[i] = l
        q0 = np.exp(A - l); q1 = 1 - q0
    return pred1, H0, H1, ll


@njit(cache=True)
def ewma_filter(e, reset, lam, v0):
    n = e.shape[0]
    h = np.empty(n)
    for t in range(n):
        if reset[t] or t == 0:
            h[t] = v0
        else:
            h[t] = lam * h[t - 1] + (1 - lam) * e[t - 1] ** 2
    return h


# ------------------------------------------------------------------ densities
def t_logpdf(z, h, nu):
    s2 = h * (nu - 2) / nu
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * np.log(np.pi * nu * s2)
            - (nu + 1) / 2 * np.log1p(z * z / (nu * s2)))


def n_logpdf(z, h):
    return -.5 * (LOG2PI + np.log(h) + z * z / h)


def sig(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


# ------------------------------------------------------------------ estimation
class Fit(dict):
    pass


def fit_garch(e, reset, dist='t', gjr=False, X=None):
    """MLE. e should be scaled to unit training variance for numerical stability (caller rescales)."""
    n = len(e)
    X = np.zeros((n, 0)) if X is None else np.ascontiguousarray(X, dtype=np.float64)
    k = X.shape[1]

    def dec(x):
        w = np.exp(np.clip(x[0], -15, 3))
        a = .35 * sig(x[1])
        g = (.35 * sig(x[3])) if gjr else 0.0
        b = (PU - a - g / 2) * sig(x[2])
        nu = 2.1 + 57.9 * sig(x[4]) if dist == 't' else np.nan
        d = np.exp(np.clip(x[5:5 + k], -20, 2)) if k else np.zeros(0)
        return w, a, b, g, nu, d

    def nll(x):
        w, a, b, g, nu, d = dec(x)
        h = garch_filter(e, reset, w, a, b, g, X, d)
        ll = t_logpdf(e, h, nu) if dist == 't' else n_logpdf(e, h)
        s = ll.sum()
        return -s if np.isfinite(s) else 1e100

    starts = [[-2.5, -1.5, 1.5, -2.0, 0.0] + [-4.0] * k, [-1.5, -1.0, 2.5, -1.0, -1.0] + [-2.5] * k]
    if k:
        starts.append([-3.0, -1.8, 1.2, -2.0, 0.0] + [-1.5] * k)
    best = min((minimize(nll, np.array(s, float), method='L-BFGS-B', options={'maxiter': 400}) for s in starts),
               key=lambda r: r.fun)
    w, a, b, g, nu, d = dec(best.x)
    return Fit(w=w, a=a, b=b, g=g, nu=nu, d=d, ok=bool(best.success), nll=float(best.fun),
               npar=3 + int(gjr) + int(dist == 't') + k)


def fit_betat(e, reset):
    def dec(x):
        w = np.exp(np.clip(x[0], -15, 3)); a = .35 * sig(x[1]); b = (PU - a) * sig(x[2]); nu = 2.1 + 57.9 * sig(x[3])
        return w, a, b, nu

    def nll(x):
        w, a, b, nu = dec(x)
        h = betat_filter(e, reset, w, a, b, nu)
        s_ = t_logpdf(e, h, nu).sum()
        return -s_ if np.isfinite(s_) else 1e100
    best = min((minimize(nll, np.array(s0, float), method='L-BFGS-B', options={'maxiter': 400})
                for s0 in ([-2.5, -1.5, 1.5, 0.0], [-1.5, -1.0, 2.5, -1.0])), key=lambda r: r.fun)
    w, a, b, nu = dec(best.x)
    return Fit(w=w, a=a, b=b, g=0.0, nu=nu, d=np.zeros(0), ok=bool(best.success), nll=float(best.fun), npar=4, kind='betat')


def fit_ms(e, reset):
    """Two-state Gaussian MS-GARCH(1,1); state 1 = high (w1/(1-a1-b1) > w0/(1-a0-b0) enforced by labels)."""
    def dec(x):
        w0, w1 = np.exp(np.clip(x[0:2], -15, 3))
        a0, a1 = .35 * sig(x[2:4])
        b0 = (PU - a0) * sig(x[4]); b1 = (PU - a1) * sig(x[5])
        p00 = .6 + .399 * sig(x[6]); p11 = .6 + .399 * sig(x[7])
        return w0, w1, a0, a1, b0, b1, p00, p11

    def nll(x):
        p = dec(x)
        _, _, _, ll = ms_filter(e, reset, *p)
        s = ll.sum()
        return -s if np.isfinite(s) else 1e100
    starts = [[-3, -0.5, -2, -1, 1, 2, 2, 2], [-2, -1, -1, -2, 2, 1, 3, 3]]
    best = min((minimize(nll, np.array(s, float), method='L-BFGS-B', options={'maxiter': 300}) for s in starts),
               key=lambda r: r.fun)
    p = dec(best.x)
    v0 = p[0] / max(1e-9, 1 - p[2] - p[4]); v1 = p[1] / max(1e-9, 1 - p[3] - p[5])
    hi = 1 if v1 >= v0 else 0
    return Fit(params=p, high=hi, ok=bool(best.success), nll=float(best.fun), npar=8)


# ------------------------------------------------------------------ forecasts for every model
MODELS = ['GARCH-N', 'GARCH-t', 'GJR-t', 'Beta-t', 'GARCH-X', 'MS-GARCH', 'EWMA']


def fit_all(e_tr, r_tr, X_tr, models=MODELS):
    F = {}
    if 'GARCH-N' in models: F['GARCH-N'] = fit_garch(e_tr, r_tr, 'n')
    if 'GARCH-t' in models: F['GARCH-t'] = fit_garch(e_tr, r_tr, 't')
    if 'GJR-t' in models: F['GJR-t'] = fit_garch(e_tr, r_tr, 't', gjr=True)
    if 'GARCH-X' in models and X_tr is not None and X_tr.shape[1]:
        F['GARCH-X'] = fit_garch(e_tr, r_tr, 't', X=X_tr)
    if 'Beta-t' in models: F['Beta-t'] = fit_betat(e_tr, r_tr)
    if 'MS-GARCH' in models: F['MS-GARCH'] = fit_ms(e_tr, r_tr)
    return F


def forecast_all(F, e, reset, X):
    """Returns dict model -> dict(h, logscore, var1, es1, var5, es5) for unit-scaled e."""
    out = {}
    n = len(e)
    X0 = np.zeros((n, 0))
    for m, f in F.items():
        if m == 'MS-GARCH':
            p1, H0, H1, ll = ms_filter(e, reset, *f['params'])
            ph = p1 if f['high'] == 1 else 1 - p1
            Hl, Hh = (H0, H1) if f['high'] == 1 else (H1, H0)
            h = (1 - ph) * Hl + ph * Hh
            o = dict(h=h, logscore=ll, p_high=ph)
            for al in (.01, .025, .05):
                o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = var_es_mix(ph, Hl, Hh, al)
        else:
            Xi = X if m == 'GARCH-X' else X0
            d = f['d'] if m == 'GARCH-X' else np.zeros(0)
            if f.get('kind') == 'betat':
                h = betat_filter(e, reset, f['w'], f['a'], f['b'], f['nu'])
            else:
                h = garch_filter(e, reset, f['w'], f['a'], f['b'], f['g'], np.ascontiguousarray(Xi, dtype=np.float64), d)
            if np.isnan(f['nu']):
                o = dict(h=h, logscore=n_logpdf(e, h))
                for al in (.01, .025, .05):
                    o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = var_es_normal(h, al)
            else:
                o = dict(h=h, logscore=t_logpdf(e, h, f['nu']))
                for al in (.01, .025, .05):
                    o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = var_es_t(h, f['nu'], al)
        out[m] = o
    h = ewma_filter(e, reset, 0.94, 1.0)
    o = dict(h=h, logscore=n_logpdf(e, h))
    for al in (.01, .025, .05):
        o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = var_es_normal(h, al)
    out['EWMA'] = o
    return out


# ------------------------------------------------------------------ tail measures and tests
def var_es_normal(h, al):
    s = np.sqrt(h); q = norm.ppf(al)
    return q * s, -norm.pdf(q) / al * s


def var_es_t(h, nu, al):
    q = tdist.ppf(al, nu)
    scale = np.sqrt(h * (nu - 2) / nu)
    es = -tdist.pdf(q, nu) / al * (nu + q * q) / (nu - 1)
    return q * scale, es * scale


def var_es_mix(p1, h0, h1, al):
    s0, s1 = np.sqrt(h0), np.sqrt(h1)
    lo = -12 * np.maximum(s0, s1); hi = np.zeros_like(lo)
    for _ in range(60):
        mid = (lo + hi) / 2
        c = (1 - p1) * norm.cdf(mid / s0) + p1 * norm.cdf(mid / s1)
        lo = np.where(c < al, mid, lo); hi = np.where(c >= al, mid, hi)
    q = (lo + hi) / 2
    es = ((1 - p1) * (-s0 * norm.pdf(q / s0)) + p1 * (-s1 * norm.pdf(q / s1))) / al
    return q, es


def qlike(e, h):
    return np.log(h) + e * e / h


def fz0(y, v, es, al):
    hit = (y <= v).astype(float)
    return -hit * (v - y) / (al * es) + v / es + np.log(-es) - 1


def kupiec_p(hits, al):
    hits = np.asarray(hits, bool); n = len(hits); x = hits.sum()
    if n == 0:
        return np.nan
    ph = min(max(x / n, 1e-12), 1 - 1e-12)
    ll = lambda p: x * np.log(p) + (n - x) * np.log(1 - p)
    return float(chi2.sf(-2 * (ll(al) - ll(ph)), 1))


def christoffersen_p(hits, al):
    """Conditional coverage (Kupiec + independence), 2 df."""
    hits = np.asarray(hits, int)
    if len(hits) < 3:
        return np.nan
    a, b = hits[:-1], hits[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    eps = 1e-12
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(b), 1)
    l_ind = (n00 * np.log(max(1 - p01, eps)) + n01 * np.log(max(p01, eps)) +
             n10 * np.log(max(1 - p11, eps)) + n11 * np.log(max(p11, eps)))
    l_0 = (n00 + n10) * np.log(max(1 - p, eps)) + (n01 + n11) * np.log(max(p, eps))
    lr_ind = -2 * (l_0 - l_ind)
    x = hits.sum(); n = len(hits)
    ph = min(max(x / n, eps), 1 - eps)
    lr_uc = -2 * ((x * np.log(al) + (n - x) * np.log(1 - al)) - (x * np.log(ph) + (n - x) * np.log(1 - ph)))
    return float(chi2.sf(lr_uc + lr_ind, 2))


def es_backtest_p(y, v, es, n_boot=2000, seed=0):
    """McNeil-Frey style: on exceedance days, mean of (y - ES)/|ES| should be 0; one-sided bootstrap p that
    realised tail losses are worse than forecast (mean < 0)."""
    m = y <= v
    if m.sum() < 3:
        return np.nan
    x = (y[m] - es[m]) / np.abs(es[m])
    rng = np.random.default_rng(seed)
    xc = x - x.mean()
    bs = rng.choice(xc, (n_boot, len(xc))).mean(1)
    return float((bs <= x.mean()).mean())


def nw_t(d, lags=None):
    """Newey-West t statistic of the mean of a time series of loss differentials."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return np.nan
    L = lags if lags is not None else int(np.floor(4 * (n / 100) ** (2 / 9)))
    u = d - d.mean()
    s = u @ u / n
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n
    return float(d.mean() / np.sqrt(s / n))


def mcs(L, alpha=0.10, B=2000, block=10, seed=0):
    """Hansen-Lunde-Nason model confidence set (T_max statistic, stationary block bootstrap).
    L: (T, M) loss matrix (lower is better). Returns list of (model index, MCS p-value)."""
    rng = np.random.default_rng(seed)
    L = L[np.all(np.isfinite(L), axis=1)]
    T, M = L.shape
    # bootstrap index matrix
    idx = np.empty((B, T), int)
    for bi in range(B):
        t = 0; pos = rng.integers(T)
        while t < T:
            idx[bi, t] = pos; t += 1
            pos = rng.integers(T) if rng.random() < 1 / block else (pos + 1) % T
    alive = list(range(M)); pvals = {}; pmax = 0.0
    while len(alive) > 1:
        Ls = L[:, alive]
        dbar = Ls.mean(0) - Ls.mean()
        boot = np.stack([Ls[i].mean(0) for i in idx]) - Ls.mean()  # (B, m)
        bd = boot - boot.mean(1, keepdims=True) - (dbar - dbar.mean())
        var = (bd ** 2).mean(0)
        tstat = dbar / np.sqrt(var)
        tb = (bd / np.sqrt(var)).max(1)
        p = float((tb >= tstat.max()).mean())
        pmax = max(pmax, p)
        worst = int(np.argmax(tstat))
        pvals[alive[worst]] = pmax
        alive.pop(worst)
    for a in alive:
        pvals.setdefault(a, 1.0)
    return pvals


# ======================================================================================== robustness models
# Hansen (1994) skewed Student-t, standardised (mean 0, variance 1); lam in (-1, 1), nu > 2.
def _skt_consts(nu, lam):
    c = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / np.sqrt(np.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = np.sqrt(1 + 3 * lam ** 2 - a ** 2)
    return a, b, c


def skt_logpdf(e, h, nu, lam):
    a, b, c = _skt_consts(nu, lam)
    z = e / np.sqrt(h)
    s = np.where(z < -a / b, 1 - lam, 1 + lam)
    return (np.log(b) + np.log(c) - (nu + 1) / 2 * np.log1p(((b * z + a) / s) ** 2 / (nu - 2)) - .5 * np.log(h))


def skt_var_es(h, nu, lam, al):
    """Lower-tail quantile and ES of the standardised skew-t scaled by sqrt(h) (al < (1-lam)/2)."""
    a, b, c = _skt_consts(nu, lam)
    sc = np.sqrt((nu - 2) / nu)
    y = tdist.ppf(al / (1 - lam), nu)                       # quantile of the t in the lower branch
    q = ((1 - lam) * sc * y - a) / b
    ey = -(nu + y * y) / (nu - 1) * tdist.pdf(y, nu) / tdist.cdf(y, nu)
    es = ((1 - lam) * sc * ey - a) / b
    s = np.sqrt(h)
    return q * s, es * s


def fit_garch_skt(e, reset, gjr=False):
    n = len(e); X = np.zeros((n, 0))

    def dec(x):
        w = np.exp(np.clip(x[0], -15, 3)); a = .35 * sig(x[1]); g = (.35 * sig(x[3])) if gjr else 0.0
        b = (PU - a - g / 2) * sig(x[2]); nu = 2.1 + 57.9 * sig(x[4]); lam = .95 * np.tanh(x[5])
        return w, a, b, g, nu, lam

    def nll(x):
        w, a, b, g, nu, lam = dec(x)
        h = garch_filter(e, reset, w, a, b, g, X, np.zeros(0))
        s_ = skt_logpdf(e, h, nu, lam).sum()
        return -s_ if np.isfinite(s_) else 1e100
    best = min((minimize(nll, np.array(s0, float), method='L-BFGS-B', options={'maxiter': 400})
                for s0 in ([-2.5, -1.5, 1.5, -2.0, 0.0, -0.1], [-1.5, -1.0, 2.5, -1.0, -1.0, 0.0])), key=lambda r: r.fun)
    w, a, b, g, nu, lam = dec(best.x)
    return Fit(w=w, a=a, b=b, g=g, nu=nu, lam=lam, d=np.zeros(0), ok=bool(best.success), nll=float(best.fun),
               npar=5 + int(gjr), kind='skt')


@njit(cache=True)
def _tlog(x, h, nu, lgc):
    s2 = h * (nu - 2) / nu
    return lgc - .5 * np.log(np.pi * nu * s2) - (nu + 1) / 2 * np.log1p(x * x / (nu * s2))


@njit(cache=True)
def ms_filter_t(e, reset, w0, w1, a0, a1, b0, b1, p00, p11, nu, lgc):
    """Gray filter with Student-t states (common nu); lgc = lgamma((nu+1)/2) - lgamma(nu/2)."""
    n = e.shape[0]
    pred1 = np.empty(n); H0 = np.empty(n); H1 = np.empty(n); ll = np.empty(n)
    pi0 = (1 - p11) / (2 - p00 - p11); pi1 = 1 - pi0
    v = (pi0 * w0 + pi1 * w1) / (1 - pi0 * (a0 + b0) - pi1 * (a1 + b1))
    if v <= 0 or not np.isfinite(v):
        v = 1.0
    q0 = pi0; q1 = pi1; h0 = v; h1 = v
    for i in range(n):
        if reset[i] or i == 0:
            q0 = pi0; q1 = pi1; h0 = v; h1 = v
            lag = v
        else:
            lag = e[i - 1] ** 2
        p0 = q0 * p00 + q1 * (1 - p11); p1 = 1 - p0
        eh = q0 * h0 + q1 * h1
        h0 = max(1e-12, w0 + a0 * lag + b0 * eh)
        h1 = max(1e-12, w1 + a1 * lag + b1 * eh)
        pred1[i] = p1; H0[i] = h0; H1[i] = h1
        A = np.log(max(p0, 1e-300)) + _tlog(e[i], h0, nu, lgc)
        B = np.log(max(p1, 1e-300)) + _tlog(e[i], h1, nu, lgc)
        m = A if A > B else B
        l = m + np.log(np.exp(A - m) + np.exp(B - m))
        ll[i] = l
        q0 = np.exp(A - l); q1 = 1 - q0
    return pred1, H0, H1, ll


def fit_ms_t(e, reset):
    def dec(x):
        w0, w1 = np.exp(np.clip(x[0:2], -15, 3))
        a0, a1 = .35 * sig(x[2:4])
        b0 = (PU - a0) * sig(x[4]); b1 = (PU - a1) * sig(x[5])
        p00 = .6 + .399 * sig(x[6]); p11 = .6 + .399 * sig(x[7])
        nu = 2.1 + 57.9 * sig(x[8])
        return w0, w1, a0, a1, b0, b1, p00, p11, nu

    def nll(x):
        p = dec(x); nu = p[8]
        lgc = gammaln((nu + 1) / 2) - gammaln(nu / 2)
        _, _, _, ll = ms_filter_t(e, reset, *p[:8], nu, lgc)
        s_ = ll.sum()
        return -s_ if np.isfinite(s_) else 1e100
    starts = [[-3, -0.5, -2, -1, 1, 2, 2, 2, 0.0], [-2, -1, -1, -2, 2, 1, 3, 3, -1.0]]
    best = min((minimize(nll, np.array(s0, float), method='L-BFGS-B', options={'maxiter': 300}) for s0 in starts),
               key=lambda r: r.fun)
    p = dec(best.x)
    v0 = p[0] / max(1e-9, 1 - p[2] - p[4]); v1 = p[1] / max(1e-9, 1 - p[3] - p[5])
    return Fit(params=p[:8], nu=p[8], high=1 if v1 >= v0 else 0, ok=bool(best.success), nll=float(best.fun), npar=9, kind='mst')


def var_es_mix_t(p1, h0, h1, nu, al):
    """Quantile and ES of a two-component mixture of scaled t (common nu); p1 = weight of component 1."""
    s0, s1 = np.sqrt(h0 * (nu - 2) / nu), np.sqrt(h1 * (nu - 2) / nu)
    lo = -40 * np.maximum(s0, s1); hi = np.zeros_like(lo)
    for _ in range(70):
        mid = (lo + hi) / 2
        c = (1 - p1) * tdist.cdf(mid / s0, nu) + p1 * tdist.cdf(mid / s1, nu)
        lo = np.where(c < al, mid, lo); hi = np.where(c >= al, mid, hi)
    q = (lo + hi) / 2
    pe = lambda s: -s * (nu + (q / s) ** 2) / (nu - 1) * tdist.pdf(q / s, nu)    # partial expectation below q
    es = ((1 - p1) * pe(s0) + p1 * pe(s1)) / al
    return q, es


def forecast_extra(F, e, reset, resid_tr=None):
    """Forecasts for the robustness models: GARCH-skt, GJR-skt, MS-GARCH-t, FHS (on the GJR-t filter).
    F: dict with 'GARCH-skt', 'GJR-skt', 'MS-GARCH-t', 'GJR-t' fits; resid_tr: training standardised GJR-t residuals."""
    out = {}
    X0 = np.zeros((len(e), 0))
    for m in ('GARCH-skt', 'GJR-skt'):
        if m in F:
            f = F[m]
            h = garch_filter(e, reset, f['w'], f['a'], f['b'], f['g'], X0, np.zeros(0))
            o = dict(h=h, logscore=skt_logpdf(e, h, f['nu'], f['lam']))
            for al in (.01, .025, .05):
                o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = skt_var_es(h, f['nu'], f['lam'], al)
            out[m] = o
    if 'MS-GARCH-t' in F:
        f = F['MS-GARCH-t']; nu = f['nu']; lgc = gammaln((nu + 1) / 2) - gammaln(nu / 2)
        p1, H0, H1, ll = ms_filter_t(e, reset, *f['params'], nu, lgc)
        ph = p1 if f['high'] == 1 else 1 - p1
        Hl, Hh = (H0, H1) if f['high'] == 1 else (H1, H0)
        o = dict(h=(1 - ph) * Hl + ph * Hh, logscore=ll, p_high=ph)
        for al in (.01, .025, .05):
            o[f'var{round(al*1000)}'], o[f'es{round(al*1000)}'] = var_es_mix_t(ph, Hl, Hh, nu, al)
        out['MS-GARCH-t'] = o
    if 'GJR-t' in F and resid_tr is not None:
        f = F['GJR-t']
        h = garch_filter(e, reset, f['w'], f['a'], f['b'], f['g'], X0, np.zeros(0))
        z = np.sort(resid_tr[np.isfinite(resid_tr)])
        o = dict(h=h, logscore=t_logpdf(e, h, f['nu']))       # density not defined for FHS; t used for reference
        for al in (.01, .025, .05):
            k = max(1, int(np.floor(al * len(z))))
            o[f'var{round(al*1000)}'] = z[k - 1] * np.sqrt(h)
            o[f'es{round(al*1000)}'] = z[:k].mean() * np.sqrt(h)
        out['FHS'] = o
    return out
