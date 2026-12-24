import numpy as np


def daily_moments(actual, predicted):
    paired = actual.notna() & predicted.notna()
    actual, predicted = actual.where(paired), predicted.where(paired)
    error = predicted - actual
    da = actual - actual.ffill().shift()
    dp = predicted - predicted.ffill().shift()
    # Center levels for stable variances. Differences use consecutive observed pairs.
    x = actual - actual.mean()
    y = predicted - predicted.mean()
    return np.nan_to_num(np.stack([
        paired, abs(error), error**2, error, x, y, x*x, y*y, x*y,
        da.notna(), da, dp, da*da, dp*dp, da*dp,
    ], axis=-1))
