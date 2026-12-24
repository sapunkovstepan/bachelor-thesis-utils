import numpy as np
from numba import njit

from .barrier_asset_at_volatility import barrier_asset_at_volatility


def barrier_recover_assets(equity, sigma_e, debt, t, df, h0, gamma, tol):
    pv = debt * df
    v = equity + pv
    sigma = sigma_e * equity / v
    sigma_lo, sigma_hi = 0.0, sigma_e
    last_sigma, last_error = 0.0, -1.0

    # A high barrier can create two volatility roots or no solution.
    # Search from high to low volatility to select the upper branch.
    if h0 > v:
        sigma = sigma_e
        best_sigma, best_error = sigma, np.inf
        for _ in range(60):
            v, error = barrier_asset_at_volatility(equity + pv, sigma, equity, sigma_e, debt, t, df, h0, gamma, tol)
            if np.isfinite(error):
                if abs(error) <= tol:
                    return v, sigma
                if error < 0:
                    sigma_lo, last_sigma, last_error = sigma, sigma, error
                    break
                sigma_hi = sigma
                if error < best_error:
                    best_sigma, best_error = sigma, error
            sigma *= 0.8
        else:
            # Refine the smallest residual between adjacent search points.
            lo, hi = best_sigma * 0.8, min(best_sigma / 0.8, sigma_e)
            sigma_hi = hi
            for _ in range(30):
                a, b = lo + (hi - lo)/3, hi - (hi - lo)/3
                _, ea = barrier_asset_at_volatility(equity + pv, a, equity, sigma_e, debt, t, df, h0, gamma, tol)
                _, eb = barrier_asset_at_volatility(equity + pv, b, equity, sigma_e, debt, t, df, h0, gamma, tol)
                if np.isfinite(ea) and (not np.isfinite(eb) or ea < eb):
                    hi = b
                else:
                    lo = a
            sigma_lo = (lo + hi)/2
            v, error = barrier_asset_at_volatility(equity + pv, sigma_lo, equity, sigma_e, debt, t, df, h0, gamma, tol)
            if not np.isfinite(error) or error > tol:
                return np.nan, np.nan
            if abs(error) <= tol:
                return v, sigma_lo
            last_sigma, last_error = sigma_lo, error
        sigma = (sigma_lo + sigma_hi)/2

    for _ in range(45):
        v, error = barrier_asset_at_volatility(v, sigma, equity, sigma_e, debt, t, df, h0, gamma, tol)
        if not np.isfinite(error):
            return np.nan, np.nan
        if abs(error) < tol:
            return v, sigma
        if error > 0:
            sigma_hi = sigma
        else:
            sigma_lo = sigma
        trial = sigma - error * (sigma - last_sigma) / (error - last_error) if error != last_error else sigma
        last_sigma, last_error = sigma, error
        sigma = trial if sigma_lo < trial < sigma_hi else (sigma_lo + sigma_hi)/2
    return np.nan, np.nan


barrier_recover_assets = njit(barrier_recover_assets)
