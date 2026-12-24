from numba import njit

from .barrier_asset_value import barrier_asset_value


def barrier_asset_at_volatility(v, sigma, equity, sigma_e, debt, t, df, h0, gamma, tol):
    v, delta = barrier_asset_value(v, sigma, equity, debt, t, df, h0, gamma, tol)
    return v, sigma * v * delta / (sigma_e * equity) - 1


barrier_asset_at_volatility = njit(barrier_asset_at_volatility)
