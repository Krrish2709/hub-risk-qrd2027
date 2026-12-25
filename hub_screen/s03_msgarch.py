"""Step 3. Two-state Markov-switching volatility filter on the VECM stock-equation innovations.

Identical in specification to 251026/code/phase7_msgarch.py and the 051126 refit (Gray-collapsed,
zero-mean Gaussian, two-state MS-GARCH(1,1)), applied to the version-5 fits:
  * innovation_t = stock return_t minus the posterior-mean VECM prediction made at t-1;
  * parameters estimated on the Phase-2 training block only (ending by 2021-12-31) and then frozen;
  * filter restarts on 2022-01-01; filtered P(high) at the close of t uses data up to t only;
  * the filter is reset after any missing panel row (no bridging of missing lags).
Also produced for each key (used by the trading engine, all strictly ex ante):
  * forecast_next: posterior-mean VECM forecast of the stock log return from t to the next period;
  * ect: equilibrium error s_t - E[beta] h*_t - E[mu] at the close of t (h* = standardised hub);
  * a one-state GARCH(1,1) fitted to the same training innovations and scored on the same dates.

  python s03_msgarch.py --task $SLURM_ARRAY_TASK_ID --ntasks $SLURM_ARRAY_TASK_COUNT
"""
import argparse
import datetime as dt
import json
import os
import warnings

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import CFG, RES, load_levels, partition_of, safe_to_csv

try:
    from numba import njit
except ImportError:  # pure-Python fallback (slow, identical numbers)
    def njit(f):
        return f

OUT = RES / 'msgarch'
PATHS = Path(os.environ.get('BSB_PATHS_DIR', OUT / 'paths'))   # per-key paths; kept off /home on the cluster
PATHS.mkdir(parents=True, exist_ok=True)
(OUT / 'fits').mkdir(parents=True, exist_ok=True)
M = CFG['msgarch']
HOLD = pd.Timestamp(M['holdout_restart'])


@njit
def ms_filter(z, resets, omega, alpha, beta, p00, p11):
    n = len(z)
    prob = np.empty(n); forecast = np.empty(n); score = np.empty(n)
    pi0 = (1 - p11) / (2 - p00 - p11); pi1 = 1 - pi0
    v = (pi0 * omega[0] + pi1 * omega[1]) / (1 - pi0 * (alpha[0] + beta[0]) - pi1 * (alpha[1] + beta[1]))
    q0 = pi0; q1 = pi1; h0 = v; h1 = v
    for i in range(n):
        if resets[i]:
            q0 = pi0; q1 = pi1; h0 = v; h1 = v
        pred0 = q0 * p00 + q1 * (1 - p11); pred1 = 1 - pred0
        eh = q0 * h0 + q1 * h1
        lagsq = v if resets[i] else z[i - 1] ** 2
        h0 = max(1e-10, omega[0] + alpha[0] * lagsq + beta[0] * eh)
        h1 = max(1e-10, omega[1] + alpha[1] * lagsq + beta[1] * eh)
        forecast[i] = pred0 * h0 + pred1 * h1
        a = np.log(pred0) - .5 * (np.log(2 * np.pi * h0) + z[i] ** 2 / h0)
        b = np.log(pred1) - .5 * (np.log(2 * np.pi * h1) + z[i] ** 2 / h1)
        mx = max(a, b); ll = mx + np.log(np.exp(a - mx) + np.exp(b - mx))
        q0 = np.exp(a - ll); q1 = np.exp(b - ll)
        prob[i] = q1; score[i] = ll
    return prob, forecast, score


@njit
def garch_filter(z, resets, omega, alpha, beta):
    n = len(z); h = np.empty(n); score = np.empty(n)
    v = omega / (1 - alpha - beta); prev = v
    for i in range(n):
        lagsq = v if resets[i] else z[i - 1] ** 2
        hp = v if resets[i] else prev
        prev = max(1e-10, omega + alpha * lagsq + beta * hp)
        h[i] = prev
        score[i] = -.5 * (np.log(2 * np.pi * prev) + z[i] ** 2 / prev)
    return h, score


def sig(y):
    return 1 / (1 + np.exp(-np.clip(y, -30, 30)))


def decode(x):
    w = np.exp(np.clip(x[:2], -15, 6)); a = M['alpha_upper'] * sig(x[2:4]); b = (M['persistence_upper'] - a) * sig(x[4:6])
    lo, hi = M['transition_diagonal_range']
    return w, a, b, lo + (hi - lo) * sig(x[6]), lo + (hi - lo) * sig(x[7])


def decode1(x):
    w = np.exp(np.clip(x[0], -15, 6)); a = M['alpha_upper'] * sig(x[1]); b = (M['persistence_upper'] - a) * sig(x[2])
    return w, a, b


def build_frame(row, fit, panel):
    """Innovations, one-step forecasts and equilibrium error on every usable date of the panel."""
    lag = fit['lag']
    z = panel[[row['stock_RIC'], row['hub_RIC']]].to_numpy(copy=True)
    z[:, 1] = (z[:, 1] - fit['hub_training_mean']) / fit['hub_training_sd']
    P = fit['posterior']
    a_s = P['alpha']['mean'][0]; ab_s = P['alpha_times_beta']['mean'][0]; am_s = P['alpha_times_mu']['mean'][0]
    g_s = np.asarray(P['gamma']['mean'])[:, 0]
    b_m, mu_m = P['beta']['mean'], P['mu']['mean']
    n = len(z)
    d = np.vstack([np.full((1, 2), np.nan), np.diff(z, axis=0)])           # d[t] = z[t] - z[t-1]
    # forecast made at the close of t of d[t+1] (stock): needs z[t] and d[t], ..., d[t-lag+1]
    Xf = np.column_stack([np.roll(d, j, axis=0) for j in range(lag)])        # columns: d[t-j] for j=0..lag-1, both series
    Xf[:lag] = np.nan
    gam = np.column_stack([g_s.reshape(lag, 2)]).reshape(-1)                # gamma rows ordered (lag j, series)
    fc = z[:, 0] * a_s - z[:, 1] * ab_s - am_s + Xf @ gam
    ect = z[:, 0] - b_m * z[:, 1] - mu_m
    # innovation at t = d[t] (stock) - forecast made at t-1
    pred_for_t = np.r_[np.nan, fc[:-1]]
    innov = d[:, 0] - pred_for_t
    df = pd.DataFrame({'date': panel.index, 'stock_logret': d[:, 0], 'hub_change_std': d[:, 1],
                       'innovation': innov, 'forecast_next': fc, 'ect': ect})
    df['position'] = np.arange(n)
    good = np.isfinite(df.innovation)
    df['usable'] = good
    tr = (df.date >= pd.Timestamp(row['block_start'])) & (df.date <= pd.Timestamp(row['block_end'])) & good
    df['training'] = tr & (df.position >= df.loc[df.date >= pd.Timestamp(row['block_start']), 'position'].min() + lag + 1)
    return df


def fit_key(row, panel):
    fp = OUT / 'fits' / f'{row["key"]}.json'
    if fp.exists():
        return json.loads(fp.read_text())
    fit = json.loads((RES / 'vecm' / f'{row["key"]}.json').read_text())
    res = dict(key=row['key'], pair_id=row['pair_id'], frequency=row['frequency'], stock_RIC=row['stock_RIC'],
               hub_RIC=row['hub_RIC'], vecm_status=fit['status'])
    try:
        if fit['status'] != 'fit_diagnostics_pass':
            raise ValueError('vecm_not_usable:' + fit['status'])
        df = build_frame(row, fit, panel)
        if int(df.training.sum()) != fit['nobs']:
            raise ValueError(f'training count mismatch {int(df.training.sum())} vs {fit["nobs"]}')
        if int(df.training.sum()) < CFG['frequencies'][row['frequency']]['min_training_innovations']:
            raise ValueError('insufficient_training_innovations')
        u = df[df.usable].copy()
        u['reset'] = u.position.diff().fillna(2).ne(1)
        train = u[u.training]
        raw = train.innovation.to_numpy(); mu = float(raw.mean()); sd = float(raw.std())
        z = (raw - mu) / sd
        rs = train.reset.to_numpy(copy=True); rs[0] = True

        def obj(x):
            s = ms_filter(z, rs, *decode(x))[2]
            return -float(s.sum()) if np.isfinite(s).all() else 1e100
        fits = [minimize(obj, np.array(s, float), method='L-BFGS-B', options={'maxiter': M['maxiter']}) for s in M['starts']]
        fin = [f for f in fits if np.isfinite(f.fun)]
        conv = [f for f in fin if f.success]
        best = min(conv or fin, key=lambda f: f.fun)
        w, a, b, p00, p11 = decode(best.x)
        proxy = w / (1 - a - b); high = int(np.argmax(proxy))
        prob, _, _ = ms_filter(z, rs, w, a, b, p00, p11)
        occ = float((prob if high else 1 - prob).mean())
        from statsmodels.tsa.stattools import adfuller
        adf = float(adfuller(raw, maxlag=min(12, len(raw) // 10), autolag='AIC')[1])
        ratio = float(proxy.max() / proxy.min())
        valid = bool(best.success and .03 <= occ <= .97 and ratio >= 1.05 and adf < .05)

        def obj1(x):
            s = garch_filter(z, rs, *decode1(x))[1]
            return -float(s.sum()) if np.isfinite(s).all() else 1e100
        g1 = min([minimize(obj1, np.array(s, float), method='L-BFGS-B', options={'maxiter': M['maxiter']})
                  for s in ([-2, -1, 1], [-1, -2, 2])], key=lambda f: f.fun)
        w1, a1, b1 = decode1(g1.x)
        parts = []
        hold = u[u.date >= HOLD].copy()
        for part in (train.copy(), hold):
            if part.empty:
                continue
            r = part.reset.to_numpy(copy=True); r[0] = True
            zz = (part.innovation.to_numpy() - mu) / sd
            pp, vv, ll = ms_filter(zz, r, w, a, b, p00, p11)
            hh, l1 = garch_filter(zz, r, w1, a1, b1)
            part['p_high_filtered'] = pp if high else 1 - pp
            part['forecast_variance'] = vv * sd ** 2
            part['ms_log_score'] = ll - np.log(sd)
            part['garch1_variance'] = hh * sd ** 2
            part['garch1_log_score'] = l1 - np.log(sd)
            parts.append(part)
        paths = pd.concat(parts, ignore_index=True)
        nxt = pd.Series(panel.index[1:], index=panel.index[:-1])
        paths['execution_date'] = paths.date.map(nxt)
        paths['partition'] = np.where(paths.training, 'training', partition_of(paths.date))
        paths.loc[(paths.partition == 'training_period'), 'partition'] = 'unused_pre2022'
        cols = ['date', 'execution_date', 'partition', 'reset', 'stock_logret', 'hub_change_std', 'innovation',
                'forecast_next', 'ect', 'p_high_filtered', 'forecast_variance', 'ms_log_score',
                'garch1_variance', 'garch1_log_score']
        safe_to_csv(paths[cols], PATHS / f'{row["key"]}.csv', index=False, float_format='%.8g')
        hold_paths = paths[paths.date >= HOLD]
        res.update(status='fit_diagnostics_pass' if valid else 'fit_diagnostics_failed', optimizer_converged=bool(best.success),
                   training_n=len(raw), training_mean=mu, training_sd=sd, training_adf_p=adf,
                   omega=w.tolist(), alpha=a.tolist(), beta=b.tolist(), p00=float(p00), p11=float(p11),
                   expected_durations=[float(1 / (1 - p00)), float(1 / (1 - p11))], high_state=high,
                   variance_ratio=ratio, training_high_share=occ, training_loglik=float(-best.fun),
                   garch1=dict(omega=float(w1), alpha=float(a1), beta=float(b1), persistence=float(a1 + b1),
                               loglik=float(-g1.fun)),
                   ms_persistence=(a + b).tolist(),
                   holdout_n=int(len(hold_paths)), holdout_resets=int(hold_paths.reset.sum()),
                   holdout_first=str(hold_paths.date.min().date()) if len(hold_paths) else '',
                   holdout_last=str(hold_paths.date.max().date()) if len(hold_paths) else '')
    except Exception as e:
        res.update(status='fit_error' if not str(e).startswith('vecm_not_usable') else 'skipped_vecm',
                   error=type(e).__name__ + ': ' + str(e)[:300])
    res['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = fp.with_suffix('.tmp'); tmp.write_text(json.dumps(res, indent=1, default=str)); tmp.replace(fp)
    print(row['key'], res['status'], res.get('error', ''), flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, default=0)
    ap.add_argument('--ntasks', type=int, default=1)
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    cand = pd.read_csv(RES / 'screen/fit_universe.csv.gz')
    cand = cand[[(RES / 'vecm' / f'{k}.json').exists() for k in cand.key]].reset_index(drop=True)
    mine = cand[cand.index % a.ntasks == a.task]
    if a.limit:
        mine = mine.head(a.limit)
    panels = {f: load_levels(f) for f in mine.frequency.unique()}
    for r in mine.to_dict('records'):
        fit_key(r, panels[r['frequency']])
