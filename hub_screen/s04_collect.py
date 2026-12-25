"""Step 4. Collect VECM and MS-GARCH results into flat files that need only pandas to read.

Outputs (results/):
  vecm_summary.csv               one row per fitted key: diagnostics and posterior moments
  msgarch_fits.csv               one row per key: status, parameters, persistence, durations, break counts
  msgarch_paths_<freq>.csv.gz    holdout (2022 onward) paths of every usable key, plus training rows for daily
  logscore_comparison.csv        MS-GARCH vs one-state GARCH predictive log score, validation and test
  pipeline_status.json           counts by step and frequency
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import FREQS, RES, safe_to_csv, write_csv_gz

PATHS = Path(os.environ.get('BSB_PATHS_DIR', RES / 'msgarch' / 'paths'))

cand = pd.read_csv(RES / 'screen/fit_universe.csv.gz')
rows = []
for k in cand.key:
    p = RES / 'vecm' / f'{k}.json'
    if not p.exists():
        rows.append(dict(key=k, status='not_run'))
        continue
    j = json.loads(p.read_text())
    P = j.pop('posterior', None)
    if P:
        j['beta_mean'] = P['beta']['mean']; j['mu_mean'] = P['mu']['mean']
        j['alpha_stock_mean'], j['alpha_hub_mean'] = P['alpha']['mean']
        if 'q025' in P['alpha']:
            j['alpha_stock_q025'], j['alpha_hub_q025'] = P['alpha']['q025']
            j['alpha_stock_q975'], j['alpha_hub_q975'] = P['alpha']['q975']
        g = np.asarray(P['gamma']['mean'])
        j['hub_lag_gamma_sum_stock_eq'] = float(g[1::2, 0].sum())
    rows.append(j)
vs = cand[['key', 'q_bh', 'granger_hub_to_stock_p', 'granger_hub_to_stock_q', 'sector', 'nobs']].merge(
    pd.DataFrame(rows).drop(columns=['q_bh'], errors='ignore'), on='key', how='left')
safe_to_csv(vs, RES / 'vecm_summary.csv', index=False)

fits = []
for k in cand.key:
    p = RES / 'msgarch' / 'fits' / f'{k}.json'
    if p.exists():
        j = json.loads(p.read_text())
        g = j.pop('garch1', None)
        if g:
            j.update({f'garch1_{a}': b for a, b in g.items()})
        for name in ('omega', 'alpha', 'beta', 'expected_durations', 'ms_persistence'):
            if isinstance(j.get(name), list):
                hi = j['high_state']
                j[f'{name}_low'], j[f'{name}_high'] = j[name][1 - hi], j[name][hi]
                del j[name]
        fits.append(j)
    else:
        fits.append(dict(key=k, status='not_run'))
ft = pd.DataFrame(fits)
safe_to_csv(ft, RES / 'msgarch_fits.csv', index=False)

usable = set(ft.loc[ft.status.eq('fit_diagnostics_pass'), 'key'])
comp = []
for f in FREQS:
    parts = []
    for k in sorted(x for x in usable if x.startswith(f + '_')):
        d = pd.read_csv(PATHS / f'{k}.csv', parse_dates=['date', 'execution_date'])
        d.insert(0, 'key', k)
        parts.append(d)
        h = d[d.partition.isin(['validation', 'test'])]
        for part, g in h.groupby('partition'):
            comp.append(dict(key=k, frequency=f, partition=part, n=len(g),
                             ms_minus_garch1_mean_logscore=float((g.ms_log_score - g.garch1_log_score).mean())))
    if parts:
        write_csv_gz(pd.concat(parts, ignore_index=True), RES / f'msgarch_paths_{f}.csv.gz', index=False, float_format='%.8g')
safe_to_csv(pd.DataFrame(comp), RES / 'logscore_comparison.csv', index=False)

status = {}
for f in FREQS:
    v = vs[vs.key.str.startswith(f + '_')]
    m = ft[ft.key.str.startswith(f + '_')]
    status[f] = dict(fit_universe=int(len(v)), vecm=v.status.fillna('not_run').value_counts().to_dict(),
                     msgarch=m.status.value_counts().to_dict())
(RES / 'pipeline_status.json').write_text(json.dumps(status, indent=2))
print(json.dumps(status, indent=2))
