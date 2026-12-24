import numpy as np
from numba import njit

from .constants import YEAR_DAYS


def debt_maturity(std, ltd, ends, amounts, settle, short_years, long_years):
    remaining = (ends - settle) / YEAR_DAYS
    live = (remaining > 0) & (amounts > 0)
    known = np.where(live, amounts, 0.0)
    residual = max(std + ltd - known.sum(), 0.0)
    short = min(max(std - known[remaining <= short_years].sum(), 0.0), residual)
    long = residual - short
    return max(remaining[live].max() if live.any() else 0.0,
               short_years if short > 0 else 0.0, long_years if long > 0 else 0.0)

debt_maturity = njit(debt_maturity)
