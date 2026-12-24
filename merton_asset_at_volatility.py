import numpy as np
from numba import njit

from .merton_equity_value import merton_equity_value


def merton_asset_at_volatility(equity, sigma, pv_debt, t, tol):
    lo, hi = equity, equity + pv_debt
    v = hi
    for _ in range(50):
        value, delta = merton_equity_value(v, sigma, pv_debt, t)
        error = value - equity
        if abs(error) <= tol * equity:
            return v
        if error > 0:
            hi = v
        else:
            lo = v
        trial = v - error / max(delta, 1e-14)
        v = trial if lo < trial < hi else (lo + hi) / 2
    return np.nan


merton_asset_at_volatility = njit(merton_asset_at_volatility)
