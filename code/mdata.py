"""Market data assembly (India / US), shared by every script.

Samples (identical for both markets): training 2014-01-01..2021-12-31, validation 2022-2023,
test 2024-01-01..2026-10-23 (the original study's test end), forward 2026-10-24..last session.
Stock returns: daily log returns of split-adjusted closes. India: data/panels/levels_daily.csv (log prices,
the original panel) extended after 23 Oct 2026 by the later price download; US: data/market/us_levels.csv.
Cross-asset regressors x_t (known before session t: built from hub moves on dates strictly before t):
  HUB   mean |standardised daily move| across the market's hub set (commodities, currencies, rates),
        standardised with training moments; scaled to training mean 1
  VIX   (front-month VIX future level on the last date before t / training mean)^2
Cash: rupee 3-month deposit rate (INR3MD=, panel) for India; 3-month T-bill yield for the US.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MK = ROOT / 'data/market'
TRAIN_END, VAL_END, TEST_END = '2021-12-31', '2023-12-31', '2026-10-23'
START = '2014-01-01'
HUBS = {'india': ['CLc1', 'LCOc1', 'NGc1', 'HGc1', 'XAU=', 'XAG=', '.DXY', 'EUR=', 'JPY=', 'CNY=', 'INR=',
                  'IN10YT=RR', 'IN3MT=RR', 'US10YT=RR'],
        'us': ['CLc1', 'LCOc1', 'NGc1', 'HGc1', 'XAU=', 'XAG=', '.DXY', 'EUR=', 'JPY=', 'CNY=',
               'US10YT=RR', 'US2YT=RR', 'US3MT=RR']}
YIELDS = {'IN10YT=RR', 'IN3MT=RR', 'US10YT=RR', 'US2YT=RR', 'US3MT=RR'}
INDEX = {'india': '.NSEI', 'us': '.SPX'}


def partition(idx):
    idx = pd.DatetimeIndex(idx)
    return np.select([idx <= TRAIN_END, idx <= VAL_END, idx <= TEST_END], ['training', 'validation', 'test'],
                     'forward')


def hub_levels(market):
    f = MK / f'{market}_levels.csv'
    lv = pd.read_csv(f, index_col=0, parse_dates=True)
    return lv


def regressors(market, sessions):
    """x_t for each session t from hub data strictly before t."""
    lv = hub_levels(market)
    hubs = [h for h in HUBS[market] if h in lv.columns]
    H = lv[hubs].apply(pd.to_numeric, errors='coerce')
    moves = pd.DataFrame({h: (H[h].diff() if h in YIELDS else np.log(H[h].where(H[h] > 0)).diff()) for h in hubs})
    moves = moves.where(moves.abs() < moves.abs().quantile(.9999) * 5)   # drop data errors
    tr = moves.loc[:TRAIN_END]
    z = ((moves - tr.mean()) / tr.std()).abs()
    hub = z.mean(axis=1, skipna=True).dropna()
    vix = pd.to_numeric(lv['VXc1'], errors='coerce').dropna() if 'VXc1' in lv.columns else None
    sessions = pd.DatetimeIndex(sessions)
    # strictly before t: as-of t minus one day
    look = sessions - pd.Timedelta(days=1)
    X = pd.DataFrame(index=sessions)
    X['HUB'] = hub.reindex(hub.index.union(look)).ffill().reindex(look).to_numpy()
    if vix is not None:
        X['VIX'] = (vix.reindex(vix.index.union(look)).ffill().reindex(look).to_numpy())
    trm = X.loc[:TRAIN_END].mean()
    X['HUB'] = X['HUB'] / trm['HUB']
    if 'VIX' in X:
        X['VIX'] = (X['VIX'] / trm['VIX']) ** 2
    return X.ffill().fillna(1.0)


def stock_returns(market):
    """Daily log returns (sessions x stocks), the market index log return, and the cash rate per day."""
    if market == 'india':
        lv = pd.read_csv(ROOT / 'data/panels/levels_daily.csv', index_col=0, parse_dates=True)
        st = [c for c in lv.columns if c.endswith('.NS')]
        P = lv[st]
        ext = ROOT / 'data/market/prices_extension.pkl'
        if ext.exists():   # extend after the panel's last date with the later download (same vendor, TRDPRC_1)
            pl = pd.read_pickle(ext)
            W = pl.pivot_table(index='Date', columns='RIC', values='Close')
            W = np.log(W.apply(pd.to_numeric, errors='coerce').astype(float))
            W.index = pd.to_datetime(W.index)
            last = P.index.max()
            common = [c for c in st if c in W.columns]
            # chain-link: add the downloaded log-return after the panel end
            add = W.loc[W.index > last, common]
            if len(add):
                base = P.loc[last, common]
                dW = W[common].diff().loc[add.index]
                P = pd.concat([P, (base + dW.cumsum())], axis=0)
        R = P.astype(float).diff().iloc[1:]
        R = R.where(R.abs() < 0.5)
        idx = pd.read_csv(MK / 'india_levels.csv', index_col=0, parse_dates=True)['.NSEI']
        cash = lv['INR3MD='] if 'INR3MD=' in lv.columns else None
        cash = np.exp(cash) / 100 if cash is not None else None   # panel stores log level
        if cash is not None:
            cash = cash.reindex(R.index).ffill()
            cash = cash.fillna(cash.dropna().iloc[-1]) if cash.notna().any() else cash
        R_full = R
    else:
        lv = pd.read_csv(MK / 'us_levels.csv', index_col=0, parse_dates=True)
        cons = pd.read_csv(MK / 'us_constituents.csv')
        st = [c for c in cons.Instrument if c in lv.columns]
        P = np.log(lv[st].apply(pd.to_numeric, errors='coerce').where(lambda x: x > 0))
        P = P.loc[START:]
        P = P[P.notna().sum(axis=1) > 0.5 * len(st)]   # US sessions
        R_full = P.diff().iloc[1:]
        R_full = R_full.where(R_full.abs() < 0.5)
        idx = lv['.SPX']
        cash = pd.to_numeric(lv['US3MT=RR'], errors='coerce') / 100
        cash = cash.reindex(R_full.index).ffill().bfill()
    R = R_full.loc[START:]
    ir = np.log(pd.to_numeric(idx, errors='coerce')).diff().reindex(R.index)
    rf = (cash.reindex(R.index).ffill().bfill() / 252) if cash is not None else pd.Series(0.0, index=R.index)
    return R, ir, rf
