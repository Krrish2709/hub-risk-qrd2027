"""Helpers shared by q2_evaluate.py and q3_extra.py."""
import numpy as np
from scipy.stats import norm
tick = lambda y, q, a: (y - q) * (a - (y < q))
pv = lambda t: 2 * norm.sf(abs(t))


def es_du(u, a=.025):
    """Du and Escanciano (2017) unconditional ES backtest on the cumulative violations H = (a-u)1(u<=a)/a."""
    H = (a - u) * (u <= a) / a
    t = np.sqrt(len(u)) * (H.mean() - a / 2) / np.sqrt(a * (1 / 3 - a / 4))
    return float(2 * norm.sf(abs(t)))
