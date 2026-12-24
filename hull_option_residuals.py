from math import exp, sqrt

import numpy as np
from numba import njit

from .compound_equity_put import compound_equity_put


def hull_option_residuals(x, td, tau, kappa, target, vega, tol):
    d2, log_sigma = x
    sigma = exp(log_sigma)
    w = sigma*sqrt(td)
    leverage = exp(-d2*w-w*w/2)
    residuals = np.empty(2)
    for i in range(2):
        price = compound_equity_put(leverage, sigma, td, tau, kappa[i], tol)
        residuals[i] = (price-target[i])/vega[i]
    return residuals


hull_option_residuals = njit(hull_option_residuals)
