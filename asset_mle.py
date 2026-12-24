import numpy as np
from scipy.optimize import minimize_scalar

from .asset_mle_loss import asset_mle_loss


def asset_mle(theta, context):
    history, settings, cache = context
    key = tuple(theta)
    if key not in cache:
        model, _, _, tol, sigma_bounds = settings
        equity, std, ltd, maturity, df, dt = history
        debt = std + (theta[0] if model == 'merton' else 1.0) * ltd
        gamma = theta[1] if model == 'black_cox' else 0.0
        barrier = theta[0] * debt * np.exp(-gamma * maturity) if model == 'black_cox' else np.zeros(len(debt))
        sigma = np.nan
        if len(equity) >= 3:
            fit = minimize_scalar(asset_mle_loss, bounds=np.log(sigma_bounds), method='bounded',
                                  args=(equity, debt, maturity, df, dt, barrier, gamma, tol))
            if np.isfinite(fit.fun):
                sigma = np.exp(fit.x)
        cache[key] = sigma
    return np.append(theta, cache[key])
