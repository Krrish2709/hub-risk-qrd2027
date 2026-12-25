"""Market data from LSEG Workspace (lseg.data; Workspace must be open).

us     current S&P 500 constituents (0#.SPX; survivorship caveat as for the NIFTY 500 universe), daily
       TR.PriceClose (split-adjusted) 2005-01-01 .. today, plus .SPX, .SPXEW and the US hub set
india  long index history for the stress tests: .NSEI, .NIFTY500, .NIFVIX and the India hub set
Hubs   commodities (CLc1, LCOc1, NGc1, HGc1, XAU=, XAG=), currencies (.DXY, EUR=, JPY=, CNY=, INR=),
       rates (US10YT=RR, US2YT=RR, US3MT=RR, IN10YT=RR, IN3MT=RR), global risk (VXc1, front VIX future;
       the .VIX index itself is not in the entitlement)
Output: data/market/{us,india}_levels.csv (wide; prices in levels, yields in percent), us_constituents.csv
"""
import logging
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import pandas as pd

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/market'
OUT.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)
CACHE = OUT / 'us_cache'
CACHE.mkdir(exist_ok=True)
START = '2005-01-01'
END = date.today().isoformat()

COMMOD = ['CLc1', 'LCOc1', 'NGc1', 'HGc1', 'XAU=', 'XAG=']
FX = ['.DXY', 'EUR=', 'JPY=', 'CNY=', 'INR=']
RATES_US = ['US10YT=RR', 'US2YT=RR', 'US3MT=RR']
RATES_IN = ['IN10YT=RR', 'IN3MT=RR']
RISK = ['VXc1']
PRICE_FIELDS = ['TRDPRC_1', 'MID_PRICE', 'BID', 'TR.PriceClose', 'TR.CLOSEPRICE']
YIELD_FIELDS = ['B_YLD_1', 'YLDTOMAT', 'A_YLD_1', 'MID_YLD_1']


def hist(ld, rics, fields, tries=3):
    for k in range(tries):
        try:
            return ld.get_history(universe=rics, fields=fields, interval='daily', start=START, end=END)
        except Exception as e:  # noqa: BLE001
            print('  retry', rics[:3] if isinstance(rics, list) else rics, str(e)[:80], flush=True)
            time.sleep(4 * (k + 1))
    return None


def one_series(ld, ric, yld=False):
    """Try field lists until one returns a usable close series."""
    cands = YIELD_FIELDS if yld else PRICE_FIELDS
    d = hist(ld, ric, None, tries=1)
    if d is not None and len(d):
        for c in cands:
            if c in d.columns and pd.to_numeric(d[c], errors='coerce').notna().sum() > 100:
                return pd.to_numeric(d[c], errors='coerce')
    for f in (['TR.PriceClose'], ['TR.CLOSEPRICE']):
        d = hist(ld, ric, f, tries=1)
        if d is not None and len(d):
            s = pd.to_numeric(d.iloc[:, 0], errors='coerce')
            if s.notna().sum() > 100:
                return s
    print('  no data', ric, flush=True)
    return None


def stocks(ld, rics, batch=25):
    out = {}
    for i in range(0, len(rics), batch):
        b = rics[i:i + batch]
        cf = CACHE / f'b{i:04d}.pkl'
        if cf.exists():
            out.update(pd.read_pickle(cf)); print('  cached', i, flush=True); continue
        t0 = time.time()
        d = hist(ld, b, ['TRDPRC_1'])
        if d is not None and len(d):
            if isinstance(d.columns, pd.MultiIndex):
                for r in d.columns.get_level_values(0).unique():
                    out[r] = pd.to_numeric(d[r].iloc[:, 0], errors='coerce')
            else:
                for r in d.columns:
                    out[r] = pd.to_numeric(d[r], errors='coerce')
        missing = [r for r in b if r not in out or out[r].notna().sum() == 0]
        for r in missing:
            s = one_series(ld, r)
            if s is not None:
                out[r] = s
        pd.to_pickle({r: out[r] for r in b if r in out}, cf)
        print(f'  stocks {i + len(b)}/{len(rics)} {time.time() - t0:.0f}s', flush=True)
    return out


def assemble(series):
    df = pd.DataFrame({k: v for k, v in series.items() if v is not None})
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated()].sort_index()
    return df


def main(which):
    import lseg.data as ld
    ld.open_session()
    if 'india' in which and not (OUT / 'india_levels.csv').exists():
        S = {}
        for r in ['.NSEI', '.NIFTY500', '.NIFVIX']:
            S[r] = one_series(ld, r)
        for r in COMMOD + FX + RISK:
            S[r] = one_series(ld, r)
        for r in RATES_IN + ['US10YT=RR']:
            S[r] = one_series(ld, r, yld=True)
        assemble(S).to_csv(OUT / 'india_levels.csv')
        print('india done', flush=True)
    if 'us' in which:
        c = ld.get_data(universe=['0#.SPX'], fields=['TR.CommonName', 'TR.GICSSector'])
        c.to_csv(OUT / 'us_constituents.csv', index=False)
        rics = c.Instrument.dropna().tolist()
        S = stocks(ld, rics)
        for r in ['.SPX', '.SPXEW']:
            S[r] = one_series(ld, r)
        for r in COMMOD + FX + RISK:
            S[r] = one_series(ld, r)
        for r in RATES_US:
            S[r] = one_series(ld, r, yld=True)
        assemble(S).to_csv(OUT / 'us_levels.csv')
        print('us done', flush=True)
    ld.close_session()


if __name__ == '__main__':
    main(sys.argv[1:] or ['india', 'us'])
