import numpy as np
import pandas as pd

from .constants import curve_cols
from .curve_integral import curve_integral


def vasicek_history(path, lookback, kappa_bounds, theta_bounds, grid_size):
    calendar = pd.read_parquet(path, columns=["Date", *curve_cols]).set_index("Date").sort_index()
    observed = calendar.loc[calendar.ne(calendar.shift()).any(axis=1)].dropna()
    curves = observed.to_numpy(dtype=float)
    maturities = np.array([1., 2., 3., 5., 7., 10., 20., 30.])
    r = np.array([curve_integral(.25, p)/.25 for p in curves])
    yields = np.array([[curve_integral(t, p)/t for t in maturities] for p in curves])
    eta = pd.Series(r, index=observed.index).diff().rolling(lookback, min_periods=min(lookback,252)).std()*np.sqrt(252)
    eta = eta.fillna(.01).clip(lower=1e-6).to_numpy()

    # Conditional Vasicek zero yields; theta is linear given kappa.
    kappa = np.geomspace(*kappa_bounds, grid_size)
    k = kappa[:, None]
    B = -np.expm1(-k*maturities)/k
    B2 = -np.expm1(-2*k*maturities)/(2*k)
    variance = (maturities-2*B+B2)/k**2
    loading = 1-B/maturities
    denominator = np.sum(loading**2, axis=1)
    states = np.empty((len(observed), 4))
    for i, (r0, vol) in enumerate(zip(r, eta)):
        response = yields[i]-r0*B/maturities+0.5*vol**2*variance/maturities
        theta = np.clip(np.sum(loading*response, axis=1)/denominator, *theta_bounds)
        best = np.argmin(np.sum((response-theta[:, None]*loading)**2, axis=1))
        states[i] = r0, kappa[best], theta[best], vol
    rates = pd.DataFrame(states, index=observed.index, columns=["r0", "kappa_r", "theta_r", "eta"])
    return rates.reindex(calendar.index).ffill()
