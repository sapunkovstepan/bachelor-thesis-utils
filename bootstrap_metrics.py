from arch.bootstrap import CircularBlockBootstrap, optimal_block_length
import numpy as np
import pandas as pd

from .constants import METRICS
from .daily_moments import daily_moments
from .metric_values import metric_values


def bootstrap_metrics(actual, predicted, rng, n_boot):
    daily_loss = (predicted - actual)**2
    if isinstance(daily_loss.columns, pd.MultiIndex):
        daily_loss = daily_loss.T.groupby(level="Ticker", sort=False).mean().T
    daily_loss = daily_loss.mean(axis=1).dropna()
    n_days, n_issues = len(daily_loss), actual.shape[1]
    if not n_days:
        return (np.full((n_issues, len(METRICS)), np.nan),
                np.full((n_boot, n_issues, len(METRICS)), np.nan), np.nan)

    block = 1
    if n_days >= 11 and daily_loss.nunique() > 1:
        block = max(1, round(optimal_block_length(daily_loss)["circular"].iat[0]))
    moments = daily_moments(actual.loc[daily_loss.index], predicted.loc[daily_loss.index])
    resampler = CircularBlockBootstrap(block, np.arange(n_days), seed=rng)
    weights = np.array([np.bincount(idx, minlength=n_days) for (idx,), _ in resampler.bootstrap(n_boot)],
                       dtype=float)
    totals = (weights @ moments.reshape(n_days, -1)).reshape(n_boot, n_issues, -1)
    return metric_values(moments.sum(axis=0)), metric_values(totals), block
