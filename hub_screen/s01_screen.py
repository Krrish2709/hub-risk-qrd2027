"""Step 1. Cointegration and Granger screen on the corrected-alignment panels (version 5).

Same rules as the 251026 relaxed screen (explore_v3.py screen()) and 051126/code/rescreen_v5.py:
  * sample = longest contiguous complete block of (stock, hub) ending no later than 2021-12-31;
    minimum 252 daily / 52 weekly / 36 monthly observations;
  * Engle-Granger: stock on hub with constant, AIC residual lags, maxlag = min(int(12*(n/100)**0.25), n//2-3);
  * ADF (constant, AIC) on levels and first differences; "both I(1)" = level p >= 0.05 and difference p < 0.05 for both;
  * added here: Granger F-tests in both directions on first differences with 5/2/2 lags (daily/weekly/monthly).
One task = one (frequency, hub). Resumable: a finished task leaves results/screen/checkpoints/<freq>_<hub>.csv.

  python s01_screen.py --task 17          # Slurm array index, 0 .. 3*79-1
  python s01_screen.py --all --workers 4  # every task locally
"""
import argparse
import multiprocessing as mp
import os
import warnings

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import numpy as np
import pandas as pd

from common import CFG, FREQS, RES, granger_f, hub_ids, hub_metadata, load_levels, longest_block, stocks

OUT = RES / 'screen' / 'checkpoints'
OUT.mkdir(parents=True, exist_ok=True)
KNOWN_BREAK = {'INREUR=R', '.WLSR'}


def tasks():
    return [(f, h) for f in FREQS for h in hub_metadata().RIC]


def adf_p(x):
    from statsmodels.tsa.stattools import adfuller
    lag = min(int(12 * (len(x) / 100) ** .25), len(x) // 2 - 2)
    return float(adfuller(x, maxlag=lag, regression='c', autolag='AIC')[1])


def run_task(i):
    from statsmodels.tsa.stattools import coint
    freq, hub = tasks()[i]
    path = OUT / f'{freq}_{hub.replace("/", "_")}.csv'
    if path.exists():
        return str(path)
    lv = load_levels(freq)
    tr = lv.loc[:CFG['train_end']]
    meta = hub_metadata().set_index('RIC')
    ids = hub_ids()
    fc = CFG['frequencies'][freq]
    lags = fc['lags']
    rows = []
    hub_adf = {}
    for s in stocks().itertuples():
        xy = tr[[s.RIC, hub]].to_numpy()
        a, b = longest_block(np.isfinite(xy).all(axis=1))
        row = dict(pair_id=f'{ids[hub]}_{s.stock_id}', frequency=freq, hub_RIC=hub, stock_RIC=s.RIC,
                   sector=getattr(s, 'sector', ''), nobs=b - a,
                   block_start=str(tr.index[a].date()) if b > a else '', block_end=str(tr.index[b - 1].date()) if b > a else '',
                   hub_transform=meta.loc[hub, 'transform'], known_break=hub in KNOWN_BREAK,
                   status='skipped', reason='insufficient_consecutive_history', p=np.nan, both_I1=False)
        if b - a >= fc['minimum_block']:
            x, y = xy[a:b, 0], xy[a:b, 1]
            if x.std() < 1e-12 or y.std() < 1e-12:
                row['reason'] = 'constant_series'
            else:
                try:
                    lag = min(int(12 * (len(x) / 100) ** .25), len(x) // 2 - 3)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        stat, p, _ = coint(x, y, trend='c', maxlag=lag, autolag='AIC')
                        sl, sd = adf_p(x), adf_p(np.diff(x))
                        key = (a, b)
                        if key not in hub_adf:
                            hub_adf[key] = (adf_p(y), adf_p(np.diff(y)))
                        hl, hd = hub_adf[key]
                    F1, p1, _, _, c1 = granger_f(x, y, lags)   # hub -> stock
                    F2, p2, _, _, c2 = granger_f(y, x, lags)   # stock -> hub
                    ols = np.polyfit(y, x, 1)
                    row.update(status='tested', reason='', p=float(p), stat=float(stat), maxlag=lag,
                               stock_level_adf_p=sl, stock_diff_adf_p=sd, hub_level_adf_p=hl, hub_diff_adf_p=hd,
                               both_I1=bool(sl >= .05 and sd < .05 and hl >= .05 and hd < .05),
                               granger_hub_to_stock_F=F1, granger_hub_to_stock_p=p1, hub_lag_coef_sum=c1,
                               granger_stock_to_hub_F=F2, granger_stock_to_hub_p=p2,
                               ols_slope=float(ols[0]), ols_intercept=float(ols[1]))
                except Exception as e:  # recorded, never hidden
                    row.update(status='error', reason=type(e).__name__ + ': ' + str(e)[:120])
        rows.append(row)
    tmp = path.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)
    print(f'{freq} {hub}: {sum(r["status"] == "tested" for r in rows)} tested', flush=True)
    return str(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', type=int)
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.task is not None:
        run_task(a.task)
    elif a.all:
        with mp.get_context('fork').Pool(a.workers) as pool:
            for _ in pool.imap_unordered(run_task, range(len(tasks()))):
                pass
    print('number of tasks:', len(tasks()))
