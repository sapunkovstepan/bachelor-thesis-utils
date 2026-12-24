from math import exp, log, sqrt
from numba import njit

from .normal import normal
from .log_normal import log_normal


def barrier_equity_value(v, sigma, pv, t, h0, gamma, df):
    x = log(v / h0)
    if x <= 0:
        return 0.0, 0.0
    var = sigma**2
    w = sigma * sqrt(t)
    mu = -log(df) / t - gamma - var / 2
    f = -2 * mu / var
    d1 = log(v / pv) / w + w/2
    image1 = exp((f - 2) * x + log_normal(d1 - 2*x/w))
    image2 = exp(f * x + log_normal(d1 - w - 2*x/w))
    reflected = v * image1 - pv * image2
    return v * normal(d1) - pv * normal(d1 - w) - reflected, normal(d1) + image1 - f * reflected/v


barrier_equity_value = njit(barrier_equity_value)
