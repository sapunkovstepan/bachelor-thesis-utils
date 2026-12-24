import numpy as np
from numba import njit

from .barrier_equity_value import barrier_equity_value


def barrier_asset_value(v, sigma, equity, debt, t, df, h0, gamma, tol):
    pv = debt * df
    lo, hi = max(equity, h0), equity + 2 * max(debt, pv, h0)
    v = min(max(v, lo), hi)
    for _ in range(40):
        value, delta = barrier_equity_value(v, sigma, pv, t, h0, gamma, df)
        error = value - equity
        if abs(error) <= tol * equity:
            return v, delta
        if error > 0:
            hi = v
        else:
            lo = v
        trial = v - error / max(delta, 1e-14)
        v = trial if lo < trial < hi else (lo + hi) / 2
    return np.nan, np.nan


barrier_asset_value = njit(barrier_asset_value)
