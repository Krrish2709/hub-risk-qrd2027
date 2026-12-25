"""Step 2. Bayesian rank-one VECM for every key in the fitting universe (NUTS, PyMC).

Model, priors and likelihood are those of the 051126 refit (bayes_v4_refit_generated.py), which is the
251026 Phase 4 model with every hub standardised by its training-block mean and SD:
    dY_t = alpha (s_{t-1} - beta h_{t-1} - mu) + sum_j Gamma_j dY_{t-j} + e_t,   Y = (stock, hub)
    beta~N(1,.5), mu~N(0,1), alpha~N(0,.1), Gamma~N(0,.2), sigma~HalfNormal(.1)
Exact QR sufficient-statistic Gaussian likelihood. Sampler ladder: (tune, target_accept) =
(2000,.97), (3000,.99), (4000,.995), 2 chains x 2000 draws, stopping at the first rung that passes
R-hat <= 1.01, bulk/tail ESS >= 400, BFMI >= .3 and zero divergences. No threshold is relaxed.

Writes results/vecm/<key>.json (summary, posterior moments used downstream) and, unless --no-posterior,
results/vecm_posterior/<key>.npz. Keys are split across Slurm array tasks: key index % ntasks == task.

  python s02_vecm.py --task $SLURM_ARRAY_TASK_ID --ntasks $SLURM_ARRAY_TASK_COUNT
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import resource
import tempfile
import time
import warnings
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
_tmp = os.environ.get('TMPDIR', tempfile.gettempdir())
os.environ.setdefault('PYTENSOR_FLAGS', f'base_compiledir={_tmp}/pytensor_{os.getpid()}')
os.environ.setdefault('MPLCONFIGDIR', f'{_tmp}/mpl_{os.getpid()}')
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

from common import CFG, RES, load_levels

OUT = RES / 'vecm'
POST = Path(os.environ.get('BSB_POSTERIOR_DIR', RES / 'vecm_posterior'))   # large: kept off /home on the cluster
OUT.mkdir(parents=True, exist_ok=True)
POST.mkdir(parents=True, exist_ok=True)
VAR = ['beta', 'mu', 'alpha', 'gamma', 'sigma']


def diagnostics(trace):
    import arviz as az
    def flat(x):
        x = x.ds if hasattr(x, 'ds') else x
        return x.to_array().values.ravel() if hasattr(x, 'to_array') else np.asarray(x).ravel()
    rh = float(np.nanmax(flat(az.rhat(trace, var_names=VAR))))
    bulk = float(np.nanmin(flat(az.ess(trace, var_names=VAR, method='bulk'))))
    tail = float(np.nanmin(flat(az.ess(trace, var_names=VAR, method='tail'))))
    ss = trace['sample_stats']
    ss = ss.ds if hasattr(ss, 'ds') else ss
    energy = ss.energy.values
    bfmi = float(np.min(np.mean(np.diff(energy, axis=1) ** 2, axis=1) / np.var(energy, axis=1)))
    div = int(ss.diverging.values.sum())
    return dict(max_rhat=rh, min_bulk_ess=bulk, min_tail_ess=tail, min_bfmi=bfmi, divergences=div,
                diagnostics_pass=bool(rh <= 1.01 and bulk >= 400 and tail >= 400 and bfmi >= .3 and div == 0))


def design(z, lag):
    delta = np.diff(z, axis=0)
    Y = delta[lag:]
    previous = z[lag:-1]
    X = np.column_stack([delta[lag - j:len(delta) - j] for j in range(1, lag + 1)])
    return Y, previous, X


def fit(row, panels, save_posterior=True):
    import pymc as pm
    freq, key = row['frequency'], row['key']
    out = OUT / f'{key}.json'
    if out.exists():
        return json.loads(out.read_text())
    lag = CFG['frequencies'][freq]['lags']
    t0 = time.time()
    seed = int(hashlib.sha256((key + '|final_bsb|v5').encode()).hexdigest()[:8], 16)
    frame = panels[freq].loc[row['block_start']:row['block_end'], [row['stock_RIC'], row['hub_RIC']]]
    z = frame.to_numpy(copy=True)
    hm, hs = float(z[:, 1].mean()), float(z[:, 1].std())
    z[:, 1] = (z[:, 1] - hm) / hs
    Y, previous, X = design(z, lag)
    res = {k: row[k] for k in ('key', 'pair_id', 'frequency', 'stock_RIC', 'hub_RIC', 'p', 'q_bh', 'block_start',
                               'block_end', 'both_I1', 'known_break', 'hub_transform')}
    res.update(hub_training_mean=hm, hub_training_sd=hs, lag=lag, nobs=len(Y), seed=seed, status='failed',
               draws=2000, chains=2, likelihood='exact_QR_Gaussian')
    try:
        with pm.Model():
            beta = pm.Normal('beta', mu=1, sigma=.5)
            mu = pm.Normal('mu', mu=0, sigma=1)
            alpha = pm.Normal('alpha', mu=0, sigma=.1, shape=2)
            gamma = pm.Normal('gamma', mu=0, sigma=.2, shape=(2 * lag, 2))
            sigma = pm.HalfNormal('sigma', sigma=.1, shape=2)
            means = np.r_[previous.mean(axis=0), X.mean(axis=0)]
            D = np.column_stack([np.ones(len(Y)), previous - means[:2], X - means[2:]])
            Q, RR = np.linalg.qr(D, mode='reduced')
            QY = Q.T @ Y
            resid = np.sum((Y - Q @ QY) ** 2, axis=0)
            intercept = alpha * (means[0] - beta * means[1] - mu) + pm.math.dot(means[2:], gamma)
            Cm = pm.math.concatenate([intercept[None, :], alpha[None, :], (-beta * alpha)[None, :], gamma], axis=0)
            sse = pm.math.sum((pm.math.dot(RR, Cm) - QY) ** 2, axis=0) + resid
            pm.Potential('likelihood', pm.math.sum(-len(Y) * pm.math.log(sigma) - .5 * sse / sigma ** 2
                                                   - .5 * len(Y) * np.log(2 * np.pi)))
            # QR likelihood equals the direct likelihood at seeded prior points (exactness check).
            rng = np.random.default_rng(seed)
            worst = 0.0
            for _ in range(20):
                bb, mm = rng.normal(1, .5), rng.normal(0, 1)
                aa, gg = rng.normal(0, .1, 2), rng.normal(0, .2, (2 * lag, 2))
                direct = (previous[:, 0] - bb * previous[:, 1] - mm)[:, None] * aa + X @ gg
                cc = np.vstack([aa * (means[0] - bb * means[1] - mm) + means[2:] @ gg, aa, -bb * aa, gg])
                exact = np.sum((RR @ cc - QY) ** 2, axis=0) + resid
                brute = np.sum((Y - direct) ** 2, axis=0)
                worst = max(worst, float(np.max(np.abs(exact - brute) / np.maximum(1, np.abs(brute)))))
            res['qr_max_relative_sse_error'] = worst
            if worst > 1e-8:
                raise ValueError('QR likelihood equivalence failed')
            for rung, (tune, target) in enumerate(CFG['vecm']['ladder']):
                trace = pm.sample(draws=2000, tune=tune, chains=2, cores=1, target_accept=target, random_seed=seed,
                                  progressbar=False, compute_convergence_checks=False)
                d = diagnostics(trace)
                res.update(d, attempts=rung + 1, tune=tune, target_accept=target)
                if d['diagnostics_pass']:
                    break
        post = trace['posterior']
        post = post.ds if hasattr(post, 'ds') else post
        A = {v: post[v].values.reshape((-1,) + post[v].values.shape[2:]) for v in VAR}
        if save_posterior:   # optional archive; a file-system error here must not discard the fit
            try:
                np.savez(POST / f'{key}.npz', **A)
                res['posterior_file'] = f'vecm_posterior/{key}.npz'
            except OSError as e:
                res['posterior_file'] = 'not_saved: ' + str(e)[:80]
        mom = {v: dict(mean=A[v].mean(axis=0).tolist(), sd=A[v].std(axis=0).tolist(),
                       q025=np.quantile(A[v], .025, axis=0).tolist(), q975=np.quantile(A[v], .975, axis=0).tolist())
               for v in VAR}
        # moments needed for the posterior-mean one-step prediction of both equations
        mom['alpha_times_beta'] = dict(mean=(A['alpha'] * A['beta'][:, None]).mean(axis=0).tolist())
        mom['alpha_times_mu'] = dict(mean=(A['alpha'] * A['mu'][:, None]).mean(axis=0).tolist())
        res['posterior'] = mom
        adj = A['alpha'][:, 0] - A['beta'] * A['alpha'][:, 1]
        res['prob_equilibrium_adjustment_negative'] = float((adj < 0).mean())
        res['prob_alpha_stock_negative'] = float((A['alpha'][:, 0] < 0).mean())
        res['status'] = 'fit_diagnostics_pass' if res['diagnostics_pass'] else 'fit_diagnostics_failed'
    except Exception as e:
        res['error'] = type(e).__name__ + ': ' + str(e)[:300]
        res['status'] = 'fit_error'
    res['wall_seconds'] = time.time() - t0
    res['peak_rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    res['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1, default=str))
    tmp.replace(out)
    print(json.dumps({k: res.get(k) for k in ('key', 'status', 'attempts', 'wall_seconds', 'error')}), flush=True)
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int, default=0)
    ap.add_argument('--ntasks', type=int, default=1)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--freq', nargs='*', default=None)
    ap.add_argument('--no-posterior', action='store_true')
    a = ap.parse_args()
    cand = pd.read_csv(RES / 'screen/fit_universe.csv.gz')
    if a.freq:
        cand = cand[cand.frequency.isin(a.freq)]
    # interleave frequencies so every task gets a similar mix of slow (daily) and fast (monthly) fits
    cand = cand.assign(_r=cand.groupby('frequency').cumcount()).sort_values(['_r', 'frequency']).reset_index(drop=True)
    mine = cand[cand.index % a.ntasks == a.task]
    if a.limit:
        mine = mine.head(a.limit)
    panels = {f: load_levels(f) for f in mine.frequency.unique()}
    print(f'task {a.task}/{a.ntasks}: {len(mine)} keys', flush=True)
    for r in mine.to_dict('records'):
        fit(r, panels, save_posterior=not a.no_posterior)
