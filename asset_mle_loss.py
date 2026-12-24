import numpy as np
from numba import njit

from .merton_asset_at_volatility import merton_asset_at_volatility
from .merton_equity_value import merton_equity_value
from .barrier_asset_value import barrier_asset_value


def asset_mle_loss(log_sigma, equity, debt, maturity, df, dt, barrier, gamma, tol):
    sigma = np.exp(log_sigma)
    log_v, log_jacobian = np.empty(len(equity)), np.empty(len(equity))
    for i in range(len(equity)):
        pv = debt[i] * df[i]
        if barrier[i] > 0:
            v, delta = barrier_asset_value(equity[i] + pv, sigma, equity[i], debt[i],
                                           maturity[i], df[i], barrier[i], gamma, tol)
        else:
            v = merton_asset_at_volatility(equity[i], sigma, pv, maturity[i], tol)
            _, delta = merton_equity_value(v, sigma, pv, maturity[i])
        if not (np.isfinite(v) and v > 0 and delta > 0):
            return np.inf
        log_v[i], log_jacobian[i] = np.log(v), np.log(v * delta)

    returns = np.diff(log_v)
    drift = returns.sum() / dt.sum()
    variance = sigma**2 * dt
    loss = np.sum(0.5 * (np.log(variance) + (returns - drift * dt)**2 / variance)
                  + log_jacobian[1:])
    if barrier[0] > 0:
        # Killed GBM density for a log-linear barrier between observations.
        distance = log_v - np.log(barrier)
        survival = -np.expm1(-2 * distance[:-1] * distance[1:] / variance)
        if np.any(survival <= 0):
            return np.inf
        loss -= np.log(survival).sum()
    return loss


asset_mle_loss = njit(asset_mle_loss)
