from math import erfc, sqrt
from numba import njit


def normal(x):
    return 0.5 * erfc(-x / sqrt(2.0))

normal = njit(normal, inline="always")
