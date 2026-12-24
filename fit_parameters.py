from itertools import product
from scipy.optimize import minimize, minimize_scalar
import numpy as np

from .calibration_loss import calibration_loss
from .asset_mle import asset_mle


def fit_parameters(predict, data, vol_col, rows, observed, baseline, cache, theta0, bounds, scalar_search=False, mle=None):
    paired = np.isfinite(observed[rows]) & np.isfinite(baseline[rows])
    n_quotes = paired.sum(axis=0)
    if not n_quotes.any():
        return np.full(len(theta0) + (mle is not None), np.nan), 0

    quoted_days = paired.any(axis=1)
    rows, paired = rows[quoted_days], paired[quoted_days]
    issue_index = np.nonzero(paired)[1]
    weights = 1 / (n_quotes[issue_index] * np.count_nonzero(n_quotes))
    args = (predict, data, vol_col, rows, observed, paired, weights, cache, mle)
    if scalar_search:
        opt = minimize_scalar(calibration_loss, args=args, bounds=bounds[0], method="bounded",
                              options={"xatol": 0.002})
    else:
        opt = minimize(calibration_loss, theta0, args=args, method="L-BFGS-B", bounds=bounds,
                       options={"eps": 1e-4, "ftol": 1e-9, "maxiter": 60})
    candidates = [theta0, np.atleast_1d(opt.x), *map(np.array, product(*bounds))]
    losses = [calibration_loss(theta, *args) for theta in candidates]
    theta = candidates[np.argmin(losses)]
    return (asset_mle(theta, mle) if mle is not None else theta), len(issue_index)
