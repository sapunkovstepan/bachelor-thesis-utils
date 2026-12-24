from math import log
import numpy as np
from numba import njit

from .normal import normal


def log_normal(x):
    if x > -12:
        return log(normal(x))
    # Mills ratio expansion for the far left tail.
    a = 1 / (x * x)
    return -0.5 * x*x - log(-x) - 0.5 * log(2*np.pi) + log(1 - a*(1 - a*(3 - a*(15 - a*(105 - 945*a)))))

log_normal = njit(log_normal)
