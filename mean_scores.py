import numpy as np

from .divide import divide


def mean_scores(scores, axis):
    return divide(np.nansum(scores, axis=axis), np.isfinite(scores).sum(axis=axis))
