from math import exp
import numpy as np
from numba import njit

from .constants import YEAR_DAYS
from .curve_integral import curve_integral


def payment_pv(j, start, days, cash, payment_rows, settle, lag, p, lag_integral):
    rows = payment_rows[j]
    rows = rows[np.searchsorted(rows, start):]
    t = (days[rows] - settle) / YEAR_DAYS
    pv = np.empty(len(rows))
    for k in range(len(rows)):
        pv[k] = cash[rows[k], j] * exp(lag_integral - curve_integral(t[k] + lag, p))
    return rows, t, pv

payment_pv = njit(payment_pv)
