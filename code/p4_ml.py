"""Phase 4: gradient-boosting variance benchmark for the indexes, done fairly.
HistGradientBoosting with a Poisson loss (log link, positive target) on squared returns, early stopping;
features: own lags of r and r^2 (1, 5, 22, 66-day means), 5-day downside sum, HUB, VIX and signed hub moves known
at the previous close. VaR = sigma_hat * quantile of standardised residuals computed OUT OF FOLD on the training
sample (5 contiguous blocks), so the quantile is not flattered by in-sample overfitting. Annual refits as p4_index.
Variants: GBM (all features) and GBM-own (own lags only). Overwrites the GBM columns of p4_index_daily_<m>.csv and
writes p4_ml_summary.csv.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels_levels as G  # noqa: E402
import p4_index as P  # noqa: E402

OWN = ['r1', 'sq1', 'sq5', 'sq22', 'sq66', 'neg5']


def model():
    return HistGradientBoostingRegressor(loss='poisson', max_iter=500, learning_rate=0.03, max_leaf_nodes=8,
                                         min_samples_leaf=200, l2_regularization=1.0, early_stopping=True,
                                         validation_fraction=0.2, n_iter_no_change=30, random_state=0)


def run(mk):
    r = P.index_returns(mk); rt = r.to_numpy() * 100
    X = P.expanding_regressors(mk, r.index).to_numpy(float)
    Z = P.signed_moves(mk, r.index).shift(1).fillna(0.0).to_numpy(float)
    Fa = P.ml_features(rt, X, Z)
    D = pd.read_csv(P.OUT / f'p4_index_daily_{mk}.csv', index_col=0, parse_dates=True)
    for name, cols in (('GBM', list(Fa.columns)), ('GBM-own', OWN)):
        out = []
        for y in range(2008, r.index.max().year + 1):
            tr = (r.index < f'{y}-01-01') & Fa.notna().all(axis=1).to_numpy()
            te = (r.index >= f'{y}-01-01') & (r.index < f'{y + 1}-01-01')
            if te.sum() == 0:
                continue
            F = Fa[cols]; ysq = rt[tr] ** 2
            m = model().fit(F[tr], ysq)
            h = np.maximum(m.predict(F[te].fillna(F[tr].mean())), 1e-4)
            # out-of-fold standardised residuals: fit on earlier blocks, predict the next block
            n = tr.sum(); b = np.array_split(np.arange(n), 5); zz = []
            rtr = rt[tr]
            for i in range(1, 5):
                fit = np.concatenate(b[:i]); mm = model().fit(F[tr].iloc[fit], ysq[fit])
                zz.append(rtr[b[i]] / np.sqrt(np.maximum(mm.predict(F[tr].iloc[b[i]]), 1e-4)))
            zz = np.concatenate(zz)
            d = pd.DataFrame(index=r.index[te]); d[f'{name}|sigma'] = np.sqrt(h) / 100
            for al in P.LEV:
                d[f'{name}|var{round(al * 1000)}'] = np.quantile(zz, al) * np.sqrt(h) / 100
            out.append(d); print(mk, name, y, flush=True)
        O = pd.concat(out)
        for c in O.columns:
            D[c] = O[c]
    D.to_csv(P.OUT / f'p4_index_daily_{mk}.csv')
    return D


if __name__ == '__main__':
    rows = []
    for mk in ('india', 'us'):
        D = run(mk)
        rows += P.summarise(mk, D)
    S = pd.DataFrame(rows)
    S.to_csv(P.OUT / 'p4_index_summary.csv', index=False)
    print('done')
