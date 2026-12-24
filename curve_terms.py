from math import exp
from numba import njit

from .curve_integral import curve_integral


def curve_terms(t, p):
    b0, b1, b2, b3, tau1, tau2 = p
    x = t / tau1
    forward = (b0 + b1 * exp(-x) + b2 * x * exp(-x)) / 100
    if b3 != 0.0:
        y = t / tau2
        forward += b3 * y * exp(-y) / 100
    return curve_integral(t, p), forward

curve_terms = njit(curve_terms)
