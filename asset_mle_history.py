import numpy as np

from .constants import YEAR_DAYS
from .curve_integral import curve_integral
from .debt_maturity import debt_maturity


def asset_mle_history(data, rows, settings):
    _, short_years, long_years, _, _ = settings
    market, curves, trade, settle, days, _, payment_rows, outstanding = data
    ends = days[payment_rows[:, -1]]
    equity, std, ltd = market[rows, :3].T
    maturity = np.array([debt_maturity(s, l, ends, outstanding[i], settle[i], short_years, long_years)
                         for i, s, l in zip(rows, std, ltd)])
    valid = ((equity > 0) & (std >= 0) & (ltd >= 0) & (std + ltd > 0) & (maturity > 0)
             & np.isfinite(curves[rows]).all(axis=1))
    equity, std, ltd, maturity, rows = equity[valid], std[valid], ltd[valid], maturity[valid], rows[valid]
    lag = (settle[rows] - trade[rows]) / YEAR_DAYS
    df = np.exp([curve_integral(l, curves[i]) - curve_integral(t + l, curves[i])
                 for i, t, l in zip(rows, maturity, lag)])
    dt = np.diff(trade[rows]) / YEAR_DAYS
    return equity, std, ltd, maturity, df, dt
