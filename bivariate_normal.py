from math import exp, pi, sqrt
from numba import njit

from .constants import NODES, WEIGHTS
from .normal import normal


def bivariate_normal(x, y, rho):
    # Integrate the bivariate normal density with respect to correlation.
    integral = 0.0
    for node, weight in zip(NODES, WEIGHTS):
        r = rho * node
        variance = 1 - r*r
        integral += weight * exp(-(x*x - 2*r*x*y + y*y)/(2*variance))/sqrt(variance)
    return max(0.0, min(normal(x), normal(y), normal(x)*normal(y) + rho*integral/(2*pi)))


bivariate_normal = njit(bivariate_normal)
