from math import exp
import numpy as np
from numba import njit


def curve_integral(t, p):
    b0, b1, b2, b3, tau1, tau2 = p
    x = t / tau1
    integral = (b0 * t - b1 * tau1 * np.expm1(-x)
                + b2 * (-tau1 * np.expm1(-x) - t * exp(-x))) / 100
    if b3 != 0.0:
        y = t / tau2
        integral += b3 * (-tau2 * np.expm1(-y) - t * exp(-y)) / 100
    return integral

curve_integral = njit(curve_integral)
