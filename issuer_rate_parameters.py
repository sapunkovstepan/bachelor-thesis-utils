import numpy as np


def issuer_rate_parameters(panel, rates, lookback):
    daily = panel.drop_duplicates("Date").set_index("Date").sort_index()
    states = rates.reindex(daily.index).copy()
    equity_return = np.log(daily["Adj Close"].where(daily["Adj Close"] > 0)).diff()
    dr = states["r0"].diff()
    states["rho"] = equity_return.rolling(lookback, min_periods=min(lookback,126)).corr(dr).fillna(0).clip(-.95, .95)
    return states
