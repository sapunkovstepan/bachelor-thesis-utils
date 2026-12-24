from math import exp, log
import numpy as np
from numba import njit


def z_spread(price, t, pv):
    if price <= 0 or len(t) == 0 or not np.isfinite(price):
        return np.nan
    pv_total = pv.sum()
    if abs(pv_total - price) <= 1e-12 * pv_total:
        return 0.0
    log_ratio = log(pv_total / price)
    a, b = log_ratio / t[-1], log_ratio / t[0]
    lo, hi = min(a, b), max(a, b)
    z = log_ratio * pv_total / np.dot(t, pv)
    for _ in range(50):
        value, duration_pv = 0.0, 0.0
        for k in range(len(t)):
            term = pv[k] * exp(-z * t[k])
            value += term
            duration_pv += t[k] * term
        if abs(value - price) <= 1e-11 * price:
            break
        if value > price:
            lo = z
        else:
            hi = z
        trial = z + (value - price) / duration_pv
        z = trial if lo < trial < hi else (lo + hi) / 2
    return z * 10_000

z_spread = njit(z_spread)
