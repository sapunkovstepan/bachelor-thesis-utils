import numpy as np

from .predict_at import predict_at
from .asset_mle import asset_mle


def calibration_loss(theta, predict, data, vol_col, rows, observed, paired, weights, cache, mle=None):
    theta = np.atleast_1d(theta)
    if mle is not None:
        theta = asset_mle(theta, mle)
    model = predict_at(predict, data, rows, vol_col, theta, observed.shape, cache)
    error = model[paired] - observed[rows][paired]
    return np.dot(weights, error**2) if np.isfinite(error).all() else 1e20
