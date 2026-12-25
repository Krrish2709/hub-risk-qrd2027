"""Experiment 1 evaluation: which risk model is best, and can anything beat it?

Per partition (validation, test, forward):
  pooled.csv  mean loss per model (QLIKE, negative log score, FZ0 at 1% and 5%), VaR hit rates, share of stocks
              rejected by Kupiec / Christoffersen / ES backtests at 5%, share of stocks where the model beats
              MS-GARCH and GARCH-t
  dm.csv      panel Diebold-Mariano: per date, cross-sectional mean loss of model minus GARCH-t; Newey-West t
  mcs.csv     model confidence set (Hansen et al., 2011; T_max, block bootstrap) on the per-date
              cross-sectional mean loss, MCS p value per model and loss; in the 90% MCS if p >= 0.10
usage: python3 code/g02_evaluate.py india|us
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gmodels as G  # noqa: E402
import mdata  # noqa: E402

MODELS = G.MODELS


def daily_losses(S, m):
    R = S['R']
    mu = R[S['part'].eq('training').to_numpy()].mean()
    y = R - mu
    h = S[f'{m}|h']
    out = {'qlike': np.log(h) + y ** 2 / h, 'nlogscore': -S[f'{m}|logscore'] + np.log(R[S['part'].eq('training').to_numpy()].std())}
    for al in (1, 5):
        v, es = S[f'{m}|var{al}'] - mu, S[f'{m}|es{al}'] - mu
        out[f'fz0_{al}'] = G.fz0(R - mu, v, es, al / 100)
    return out


def main(market):
    out = mdata.ROOT / 'results' / market
    S = pickle.load(open(out / 'forecasts.pkl', 'rb'))
    L = pd.read_csv(out / 'losses.csv')
    part = S['part']
    pooled, dm, mc = [], [], []
    DL = {m: daily_losses(S, m) for m in MODELS}
    for p in ('validation', 'test', 'forward'):
        Lp = L[L.partition.eq(p)]
        if Lp.empty:
            continue
        piv = {k: Lp.pivot(index='stock', columns='model', values=k) for k in ('qlike', 'logscore', 'fz0_1')}
        for m in MODELS:
            x = Lp[Lp.model.eq(m)]
            if x.empty:
                continue
            row = dict(partition=p, model=m, stocks=len(x), obs=int(x.n.sum()),
                       qlike=x.qlike.mean(), logscore=x.logscore.mean(), fz0_1=x.fz0_1.mean(), fz0_5=x.fz0_5.mean(),
                       hit1=np.average(x.hit1, weights=x.n), hit5=np.average(x.hit5, weights=x.n),
                       kupiec_rej1=(x.kupiec1 < .05).mean(), kupiec_rej5=(x.kupiec5 < .05).mean(),
                       cc_rej1=(x.cc1 < .05).mean(), cc_rej5=(x.cc5 < .05).mean(),
                       esbt_rej1=(x.esbt1.dropna() < .05).mean(), esbt_rej5=(x.esbt5.dropna() < .05).mean())
            for ref in ('MS-GARCH', 'GARCH-t'):
                if m != ref:
                    row[f'beats_{ref}_qlike'] = (piv['qlike'][m] < piv['qlike'][ref]).mean()
                    row[f'beats_{ref}_logscore'] = (piv['logscore'][m] > piv['logscore'][ref]).mean()
                    row[f'beats_{ref}_fz0_1'] = (piv['fz0_1'][m] < piv['fz0_1'][ref]).mean()
            pooled.append(row)
        sel = part.eq(p).to_numpy()
        for loss in ('qlike', 'nlogscore', 'fz0_1', 'fz0_5'):
            M = pd.DataFrame({m: DL[m][loss][sel].mean(axis=1) for m in MODELS}).dropna()
            for m in MODELS:
                if m == 'GARCH-t':
                    continue
                d = (M[m] - M['GARCH-t']).to_numpy()
                dm.append(dict(partition=p, loss=loss, model=m, mean_diff_vs_garch_t=d.mean(), nw_t=G.nw_t(d), days=len(d)))
            if len(M) > 30:
                pv = G.mcs(M.to_numpy(), B=1000, block=10)
                for i, m in enumerate(M.columns):
                    mc.append(dict(partition=p, loss=loss, model=m, mean_loss=M[m].mean(), mcs_p=pv[i], in_mcs90=pv[i] >= .10))
    pd.DataFrame(pooled).to_csv(out / 'eval_pooled.csv', index=False)
    pd.DataFrame(dm).to_csv(out / 'eval_dm.csv', index=False)
    pd.DataFrame(mc).to_csv(out / 'eval_mcs.csv', index=False)
    pd.set_option('display.width', 220)
    print(pd.DataFrame(pooled)[['partition', 'model', 'qlike', 'logscore', 'fz0_1', 'hit1', 'hit5', 'kupiec_rej1', 'cc_rej1', 'beats_MS-GARCH_qlike']].round(4).to_string())
    print(pd.DataFrame(mc).pivot_table(index=['partition', 'model'], columns='loss', values='mcs_p').round(3))
    print(pd.DataFrame(dm).pivot_table(index=['partition', 'model'], columns='loss', values='nw_t').round(2))


if __name__ == '__main__':
    main(sys.argv[1])
