import numpy as np
from numba import njit

from .merton_equity_value import merton_equity_value


def merton_recover_assets(equity, sigma_e, debt, t, df, tol):
    pv = debt * df
    v = equity + pv
    sigma = sigma_e * equity / v
    sigma_lo, sigma_hi = 0.0, sigma_e
    last_sigma, last_error = 0.0, -1.0

    for _ in range(45):
        v_lo, v_hi = equity, equity + pv
        for _ in range(40):
            value, delta = merton_equity_value(v, sigma, pv, t)
            error = value - equity
            if abs(error) <= tol * equity:
                break
            if error > 0:
                v_hi = v
            else:
                v_lo = v
            trial = v - error / max(delta, 1e-14)
            v = trial if v_lo < trial < v_hi else (v_lo + v_hi) / 2

        else:
            return np.nan, np.nan

        error = sigma * v * delta / (sigma_e * equity) - 1
        if abs(error) < tol:
            return v, sigma
        if error > 0:
            sigma_hi = sigma
        else:
            sigma_lo = sigma
        trial = sigma - error * (sigma - last_sigma) / (error - last_error) if error != last_error else sigma
        last_sigma, last_error = sigma, error
        sigma = trial if sigma_lo < trial < sigma_hi else (sigma_lo + sigma_hi) / 2
    return np.nan, np.nan


merton_recover_assets = njit(merton_recover_assets)
