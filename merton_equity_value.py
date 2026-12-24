from math import log, sqrt
from numba import njit

from .normal import normal


def merton_equity_value(v, sigma, pv, t):
    w = sigma * sqrt(t)
    d1 = log(v / pv) / w + w / 2
    return v * normal(d1) - pv * normal(d1 - w), normal(d1)


merton_equity_value = njit(merton_equity_value)
