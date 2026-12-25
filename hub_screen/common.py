"""Shared paths, configuration and small numerical helpers for the version-5 pipeline.

All paths are relative to the root of the "Final Broke Street Bets" folder, so the same code runs on the
Mac, on the HPC, or anywhere the folder is copied. Set BSB_ROOT to override.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('BSB_ROOT', Path(__file__).resolve().parents[1]))
DATA = ROOT / 'data'
RES = ROOT / 'results'
CFG = json.loads((Path(__file__).resolve().parent / 'config.json').read_text())
FREQS = ('daily', 'weekly', 'monthly')


def load_levels(freq):
    """Log-price panel (stocks in log; hubs in log or native level as recorded in hub_metadata.csv)."""
    return pd.read_csv(DATA / f'panels/levels_{freq}.csv', index_col=0, parse_dates=True)


def stocks():
    return pd.read_csv(DATA / 'universe/stocks_500.csv', encoding='utf-8-sig')


def hub_metadata():
    return pd.read_csv(DATA / 'panels/hub_metadata.csv')


def hub_ids():
    """Stable hub identifiers: the 251026 identifiers where the hub existed, new identifiers otherwise."""
    old = pd.read_csv(DATA / 'universe/hubs_80_metadata.csv').set_index('RIC').hub_id.to_dict()
    n = max(int(v[1:]) for v in old.values())
    out = {}
    for ric in hub_metadata().RIC:
        if ric in old:
            out[ric] = old[ric]
        else:
            n += 1
            out[ric] = f'H{n:03d}'
    return out


def longest_block(mask):
    """Start and end (exclusive) of the longest run of True; earliest run on ties."""
    d = np.diff(np.r_[False, mask, False].astype(int))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if not len(s):
        return 0, 0
    i = int(np.argmax(e - s))
    return int(s[i]), int(e[i])


def bh_qvalues(p):
    """Benjamini-Hochberg adjusted p-values (q-values); NaN entries stay NaN and are not counted."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = ok.sum()
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def granger_f(y, x, lags):
    """F-test that lags of dx do not help predict dy, given lags of dy and a constant (both in differences).

    y, x: level series (1-D, finite, same length). Returns (F, p, df1, df2, sum_of_x_lag_coefficients).
    """
    from scipy import stats
    dy, dx = np.diff(y), np.diff(x)
    n = len(dy) - lags
    if n <= 2 * lags + 5:
        return np.nan, np.nan, lags, np.nan, np.nan
    Y = dy[lags:]
    ly = np.column_stack([dy[lags - j:len(dy) - j] for j in range(1, lags + 1)])
    lx = np.column_stack([dx[lags - j:len(dx) - j] for j in range(1, lags + 1)])
    c = np.ones((n, 1))
    Xr = np.hstack([c, ly])
    Xu = np.hstack([c, ly, lx])
    br, *_ = np.linalg.lstsq(Xr, Y, rcond=None)
    bu, *_ = np.linalg.lstsq(Xu, Y, rcond=None)
    rss_r = float(np.sum((Y - Xr @ br) ** 2))
    rss_u = float(np.sum((Y - Xu @ bu) ** 2))
    df1, df2 = lags, n - Xu.shape[1]
    if rss_u <= 0 or df2 <= 0:
        return np.nan, np.nan, df1, df2, np.nan
    F = ((rss_r - rss_u) / df1) / (rss_u / df2)
    return float(F), float(stats.f.sf(F, df1, df2)), df1, df2, float(bu[1 + lags:].sum())


def partition_of(dates):
    dates = pd.DatetimeIndex(dates)
    return np.where(dates <= pd.Timestamp(CFG['train_end']), 'training_period',
                    np.where(dates <= pd.Timestamp(CFG['validation_end']), 'validation', 'test'))


def write_csv_gz(df, path, chunks=40, **kw):
    """Write <path> (ending .csv.gz): plain CSV written in row chunks, then compressed by the system gzip.

    On the cluster, single very large pandas writes failed with 'OSError: [Errno 14] Bad address' while
    ordinary file writes of the same size succeeded; writing in chunks avoids the large single buffer.
    """
    import subprocess
    path = Path(path)
    plain = path.with_suffix('')            # x.csv.gz -> x.csv
    n = max(1, min(chunks, len(df)))
    with open(plain, 'w', newline='') as fh:
        for i, part in enumerate(np.array_split(np.arange(len(df)), n)):
            df.iloc[part].to_csv(fh, header=(i == 0), **kw)
    try:
        subprocess.run(['gzip', '-f', str(plain)], check=True)
    except Exception:
        pass
    return path if path.exists() else plain


def safe_to_csv(df, path, **kw):
    """Render the CSV in memory, then write the bytes in 8 MB blocks.

    On the cluster, pandas' streaming CSV writer fails with 'OSError: [Errno 14] Bad address' on large
    tables, while plain Python writes of the same size succeed; this keeps the kernel writes in Python.
    """
    data = df.to_csv(None, **kw).encode('utf-8')
    with open(path, 'wb') as fh:
        for i in range(0, len(data), 8 << 20):
            fh.write(data[i:i + (8 << 20)])
    return Path(path)


def write_csv_gz(df, path, **kw):   # supersedes the earlier definition above
    import subprocess
    path = Path(path)
    plain = path.with_suffix('')
    safe_to_csv(df, plain, **kw)
    try:
        subprocess.run(['gzip', '-f', str(plain)], check=True)
    except Exception:
        pass
    return path if path.exists() else plain
